"""BF16 LayerNorm for the contiguous SAM crop output of the OP001 hook."""

import torch
import triton
import triton.language as tl


@triton.jit
def ocr_op038_sam_crop_layer_norm(source, weight, bias, output,
                                 WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                                 ROWS: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    column = tl.arange(0, BLOCK)
    valid = column < WIDTH
    offsets = row[:, None] * WIDTH + column[None, :]
    value = tl.load(source + offsets, valid[None, :], 0).to(tl.float32)
    mean = tl.sum(value, axis=1) / WIDTH
    centered = tl.where(valid[None, :], value - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / WIDTH
    scale = tl.rsqrt(variance + EPS)
    gain = tl.load(weight + column, valid, 0).to(tl.float32)
    shift = tl.load(bias + column, valid, 0).to(tl.float32)
    normalized = centered * scale[:, None]
    tl.store(output + offsets, normalized * gain[None, :] + shift[None, :], valid[None, :])


def sam_crop_layer_norm(value, weight, bias, rows=4, warps=4):
    """Apply the SAM crop affine normalization to packed 768-wide rows."""
    output = torch.empty_like(value)
    width = 768
    grid = (value.numel() // (width * rows),)
    ocr_op038_sam_crop_layer_norm[grid](
        value, weight, bias, output, width, 1024, rows, 1e-6,
        num_warps=warps, enable_fp_fusion=False,
    )
    return output

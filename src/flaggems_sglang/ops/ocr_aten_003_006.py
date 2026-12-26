"""Small dense SwiGLU for the recorded OCR Decode layouts."""

import torch
import triton
import triton.language as tl


@triton.jit
def ocr_op003_swiglu(source, destination, count, width: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = index < count
    offset = index + (index // width) * width
    left = tl.load(source + offset, valid, 0).to(tl.float32)
    right = tl.load(source + offset + width, valid, 0).to(tl.float32)
    silu = tl.fdiv(left, 1.0 + tl.exp(-left))
    tl.store(destination + index, silu * right, valid)


def swiglu_decode(source):
    rows, columns = source.shape
    width = columns // 2
    count = rows * width
    destination = torch.empty((rows, width), dtype=source.dtype, device=source.device)
    tile = 512
    ocr_op003_swiglu[(triton.cdiv(count, tile),)](source, destination, count, width, tile, num_warps=4)
    return destination

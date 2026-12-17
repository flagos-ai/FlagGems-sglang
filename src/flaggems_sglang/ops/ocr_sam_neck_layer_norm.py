"""Ordered BF16 SAM neck normalization on FlagTree's MP31 backend."""

import torch
import triton
import triton.language as tl


SHAPES = ((1, 256, 64, 64), (16, 256, 40, 40))
# Pixels per CTA, warps, and unroll factor for each qualified height.
LAUNCH_CONFIGS = {64: (8, 2, 2), 40: (16, 4, 4)}


@triton.jit
def _bf16(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _split_channels(values, ROWS: tl.constexpr, PIXELS: tl.constexpr):
    halves = tl.reshape(values, (2, ROWS // 2, PIXELS))
    return tl.split(tl.permute(halves, (1, 2, 0)))


@triton.jit
def _fold_lanes(partial, PIXELS: tl.constexpr, LANES: tl.constexpr, STEPS: tl.constexpr):
    for step in tl.static_range(STEPS):
        left, right = _split_channels(partial, LANES >> step, PIXELS)
        partial = left + right
    return _bf16(tl.reshape(partial, (PIXELS,)) * (1.0 / 256))


@triton.jit
def _ordered_stats(source, offset, valid, SPATIAL: tl.constexpr, EPS: tl.constexpr,
                   PIXELS: tl.constexpr, LANES: tl.constexpr, STEPS: tl.constexpr,
                   UNROLL: tl.constexpr):
    # Keep one partial per reduction lane and advance in the TorchMUSA channel order.
    acc = tl.full((LANES, PIXELS), 0, tl.float32)
    for group in tl.range(0, 256 // LANES, loop_unroll_factor=UNROLL):
        value = tl.load(source + offset + group * LANES * SPATIAL, valid, 0).to(tl.float32)
        acc = acc + value
    mean = _fold_lanes(acc, PIXELS, LANES, STEPS)
    sum_square = tl.full((LANES, PIXELS), 0, tl.float32)
    for group in tl.range(0, 256 // LANES, loop_unroll_factor=UNROLL):
        value = tl.load(source + offset + group * LANES * SPATIAL, valid, 0).to(tl.float32)
        centered = _bf16(value - mean[None, :])
        sum_square = sum_square + _bf16(centered * centered)
    variance = _fold_lanes(sum_square, PIXELS, LANES, STEPS)
    std = _bf16(tl.sqrt(_bf16(variance + EPS)))
    return mean, std


@triton.jit
def ocr_sam_neck_ft_streamed(
    source, weight, bias, output, SPATIAL: tl.constexpr, EPS: tl.constexpr,
    PIXELS: tl.constexpr, LANES: tl.constexpr, STEPS: tl.constexpr, UNROLL: tl.constexpr,
):
    channel = tl.arange(0, LANES)
    pixel = tl.program_id(0) * PIXELS + tl.arange(0, PIXELS)
    offset = (tl.program_id(1) * 256 + channel[:, None]) * SPATIAL + pixel[None, :]
    valid = pixel[None, :] < SPATIAL
    mean, std = _ordered_stats(source, offset, valid, SPATIAL, EPS, PIXELS, LANES, STEPS, UNROLL)
    for group in tl.range(0, 256 // LANES, loop_unroll_factor=UNROLL):
        index = channel + group * LANES
        out_offset = offset + group * LANES * SPATIAL
        value = tl.load(source + out_offset, valid, 0).to(tl.float32)
        gain = tl.load(weight + index).to(tl.float32)
        shift = tl.load(bias + index).to(tl.float32)
        centered = _bf16(value - mean[None, :])
        normalized = _bf16(tl.div_rn(centered, std[None, :]))
        tl.store(output + out_offset, _bf16(gain[:, None] * normalized) + shift[:, None], valid)


def sam_neck_layer_norm(value, weight, bias, eps):
    n, _, height, width = value.shape
    spatial = height * width
    pixels, warps, unroll = LAUNCH_CONFIGS[height]
    lanes, steps = (32, 5) if height == 40 else (8, 3)
    result = torch.empty_like(value)
    with torch.musa.device(value.device):
        ocr_sam_neck_ft_streamed[(triton.cdiv(spatial, pixels), n)](
            value, weight, bias, result, spatial, eps, pixels, lanes, steps, unroll,
            num_warps=warps, enable_fp_fusion=False,
        )
    return result

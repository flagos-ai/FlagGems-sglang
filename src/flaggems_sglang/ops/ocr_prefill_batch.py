"""Shape-specific Unlimited-OCR operators for MUSA."""

import math

import torch
import triton
import triton.language as tl

from .moe_sum_reduce import _moe_sum_reduce_kernel


@triton.jit
def ocr_op020_patchify(value, patches, S0: tl.constexpr, S1: tl.constexpr,
                       S2: tl.constexpr, S3: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    feature = tl.program_id(1) * 256 + tl.arange(0, 256)
    image, patch = row // 1600, row % 1600
    channel, position = feature // 256, feature % 256
    y = (patch // 40)[:, None] * 16 + (position // 16)[None, :]
    x = (patch % 40)[:, None] * 16 + (position % 16)[None, :]
    offset = image[:, None] * S0 + channel[None, :] * S1 + y * S2 + x * S3
    pixel = tl.load(value + offset)
    tl.store(patches + row[:, None] * 768 + feature[None, :], pixel)


@triton.jit
def ocr_op020_patch_projection(patches, weight, bias, output, LAST: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    result = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(768 // BK):
        feature = block * BK + k
        pixels = tl.load(patches + row[:, None] * 768 + feature[None, :])
        filters = tl.load(weight + feature[:, None] + column[None, :] * 768)
        result = tl.dot(pixels, filters, result)
    result += tl.load(bias + column).to(tl.float32)[None, :]
    if LAST:
        offset = row[:, None] * 768 + column[None, :]
    else:
        offset = (row // 1600)[:, None] * (768 * 1600) + column[None, :] * 1600 + (row % 1600)[:, None]
    tl.store(output + offset, result)


def sam_crop_projection(value, weight, bias, channels_last, rows=64, cols=64, warps=4):
    patches = torch.empty((25600, 768), dtype=value.dtype, device=value.device)
    ocr_op020_patchify[(1600, 3)](value, patches, *value.stride(), num_warps=4)
    packed_weight = weight.contiguous().view(768, 768)
    if channels_last:
        output = torch.empty((16, 40, 40, 768), device=value.device, dtype=value.dtype)
    else:
        output = torch.empty((16, 768, 40, 40), device=value.device, dtype=value.dtype)
    ocr_op020_patch_projection[(25600 // rows, 768 // cols)](
        patches, packed_weight, bias, output, channels_last, rows, cols, 64,
        num_warps=warps, num_stages=2,
    )
    if channels_last:
        return output
    return output.permute(0, 2, 3, 1)


def prefill_expert_sum(values, output, scaling):
    tokens, experts, width = values.shape
    _moe_sum_reduce_kernel[(tokens,)](
        values, output, tokens, experts, width, *values.stride(), *output.stride(), scaling,
        BLOCK_M=1, BLOCK_N=2048, num_warps=2, num_stages=1,
    )


@triton.jit
def ocr_op055_merge_segments(a, b, a_lse, b_lse, output, tokens,
                             HEADS: tl.constexpr, WIDTH: tl.constexpr,
                             A_HEAD: tl.constexpr, A_TOKEN: tl.constexpr,
                             B_HEAD: tl.constexpr, B_TOKEN: tl.constexpr,
                             ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row < tokens * HEADS
    head, token = row % HEADS, row // HEADS
    left = tl.load(a_lse + head * A_HEAD + token * A_TOKEN, valid, -math.inf)
    right = tl.load(b_lse + head * B_HEAD + token * B_TOKEN, valid, -math.inf)
    shift = tl.maximum(left, right)
    left_exp = tl.exp(left - shift)
    right_exp = tl.exp(right - shift)
    denominator = left_exp + right_exp
    left_weight = left_exp / denominator
    right_weight = right_exp / denominator
    offset = row[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
    av = tl.load(a + offset, valid[:, None], 0).to(tl.float32)
    bv = tl.load(b + offset, valid[:, None], 0).to(tl.float32)
    merged = av * left_weight[:, None] + bv * right_weight[:, None]
    tl.store(output + offset, merged, valid[:, None])


def merge_segments(a, a_lse, b, b_lse, rows=4):
    tokens, heads, width = a.shape
    output = torch.empty_like(a)
    ocr_op055_merge_segments[(triton.cdiv(tokens * heads, rows),)](
        a, b, a_lse, b_lse, output, tokens, heads, width, *a_lse.stride(), *b_lse.stride(), rows,
        num_warps=4, enable_fp_fusion=False,
    )
    return output


@triton.jit
def _rotate(tensor, index, col, cos, sin, valid):
    left = tl.load(tensor + index + col, valid, 0).to(tl.float32)
    right = tl.load(tensor + index + col + 64, valid, 0).to(tl.float32)
    left_cos = (left * cos).to(tl.bfloat16).to(tl.float32)
    right_sin = (right * sin).to(tl.bfloat16).to(tl.float32)
    right_cos = (right * cos).to(tl.bfloat16).to(tl.float32)
    left_sin = (left * sin).to(tl.bfloat16).to(tl.float32)
    tl.store(tensor + index + col, left_cos - right_sin, valid)
    tl.store(tensor + index + col + 64, right_cos + left_sin, valid)


@triton.jit
def ocr_op060_prefill_rope(query, key, positions, cache, tokens,
                          Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr,
                          ROWS: tl.constexpr, GROUP: tl.constexpr):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, GROUP * 64)
    head = tl.program_id(1) * GROUP + col // 64
    lane = col % 64
    position = tl.load(positions + token, token < tokens, 0).to(tl.int32)
    angle = position[:, None] * 128 + lane[None, :]
    cos = tl.load(cache + angle).to(tl.float32)
    sin = tl.load(cache + angle + 64).to(tl.float32)
    valid = (token[:, None] < tokens) & (head[None, :] < 10)
    elements = (head * 128 + lane)[None, :]
    _rotate(query, token[:, None] * Q_STRIDE, elements, cos, sin, valid)
    _rotate(key, token[:, None] * K_STRIDE, elements, cos, sin, valid)


def prefill_rope(positions, query, key, cache, rows=2, heads=4, warps=4):
    tokens = query.shape[0]
    ocr_op060_prefill_rope[(triton.cdiv(tokens, rows), triton.cdiv(10, heads))](
        query, key, positions, cache, tokens, query.stride(0), key.stride(0), rows, heads,
        num_warps=warps, enable_fp_fusion=False,
    )
    return query, key

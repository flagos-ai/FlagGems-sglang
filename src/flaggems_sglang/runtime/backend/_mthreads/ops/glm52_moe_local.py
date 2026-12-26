# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MUSA expert routing, reordering and FP8 quantization for GLM-5.2."""

import torch
import triton
import triton.language as tl


@triton.jit
def _glm52_ep_scatter_rows(
    values, scales, expert_ids, cursors, output, output_scales, output_index,
    rows, capacity, VALUE_STRIDE: tl.constexpr, SCALE_STRIDE: tl.constexpr,
    ID_STRIDE: tl.constexpr, OUTPUT_STRIDE: tl.constexpr, OUT_SCALE_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
):
    columns = tl.arange(0, 8192)
    scale_columns = tl.arange(0, 64)
    for row_id in range(tl.program_id(0), rows, tl.num_programs(0)):
        row = row_id.to(tl.int64)
        value = tl.load(values + row * VALUE_STRIDE + columns, columns < 6144, other=0)
        scale = tl.load(scales + row * SCALE_STRIDE + scale_columns, scale_columns < 48, other=0)
        for slot in range(8):
            expert = tl.load(expert_ids + row * ID_STRIDE + slot)
            if (expert >= 0) & (expert < 32):
                dest = tl.atomic_add(cursors + expert, 1, sem="relaxed").to(tl.int64)
                if (dest >= 0) & (dest < capacity):
                    tl.store(output + dest * OUTPUT_STRIDE + columns, value, columns < 6144)
                    tl.store(output_scales + dest * OUT_SCALE_STRIDE + scale_columns, scale, scale_columns < 48)
                    tl.store(output_index + row * INDEX_STRIDE + slot, dest)


def glm52_ep_scatter(values, scales, expert_ids, padded_counts, cursors, output,
                      output_scales, m_indices, output_index):
    from flaggems_sglang.ops.ep_scatter import _prepare

    rows = values.shape[0]
    with torch.musa.device(values.device):
        # The contiguous GEMM reads a local expert ID on every padded row.
        _prepare[(32,)](padded_counts, padded_counts, cursors, m_indices,
                        32, 1, 1, 1, 1, 32, 1024, num_warps=4)
        # The received row count varies by layer and is a runtime kernel argument.
        _glm52_ep_scatter_rows[(min(rows, 8192),)](
            triton.reinterpret(values, tl.uint8), scales, expert_ids, cursors,
            triton.reinterpret(output, tl.uint8), output_scales, output_index,
            rows, output.shape[0], values.stride(0), scales.stride(0), expert_ids.stride(0),
            output.stride(0), output_scales.stride(0), output_index.stride(0), num_warps=8,
        )


@triton.jit
def _glm52_ep_gather(
    values, expert_ids, weights, indices, output, rows,
    VALUE_STRIDE: tl.constexpr, ID_STRIDE: tl.constexpr, WEIGHT_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr, OUTPUT_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    column = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for row_id in range(tl.program_id(1), rows, tl.num_programs(1)):
        row = row_id.to(tl.int64)
        accumulator = tl.zeros((BLOCK,), tl.float32)
        for slot in range(8):
            expert = tl.load(expert_ids + row * ID_STRIDE + slot)
            if expert >= 0:
                source = tl.load(indices + row * INDEX_STRIDE + slot).to(tl.int64)
                weight = tl.load(weights + row * WEIGHT_STRIDE + slot)
                value = tl.load(values + source * VALUE_STRIDE + column).to(tl.float32)
                accumulator += value * weight
        tl.store(output + row * OUTPUT_STRIDE + column, accumulator.to(output.dtype.element_ty))


def glm52_ep_gather(values, expert_ids, weights, indices, output):
    rows = output.shape[0]
    block = 1024
    with torch.musa.device(output.device):
        _glm52_ep_gather[(output.shape[1] // block, min(rows, 1024))](
            values, expert_ids, weights, indices, output, rows, values.stride(0),
            expert_ids.stride(0), weights.stride(0), indices.stride(0), output.stride(0),
            block, num_warps=2,
        )


@triton.jit
def _glm52_prefill_group_quant(x, output, scales, eps, fp8_min, fp8_max):
    groups = tl.program_id(0) * 16 + tl.arange(0, 16)
    offsets = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    values = tl.load(x + offsets).to(tl.float32)
    maxima = tl.maximum(tl.max(tl.abs(values), axis=1), eps)
    scale = maxima / fp8_max
    inverse = 1.0 / scale
    inverse = inverse * (2.0 - scale * inverse)
    quantized = tl.clamp(values * inverse[:, None], fp8_min, fp8_max)
    tl.store(output + offsets, quantized.to(output.dtype.element_ty))
    tl.store(scales + groups, scale)


def glm52_prefill_group_quant(x, output, scales, eps):
    with torch.musa.device(x.device):
        _glm52_prefill_group_quant[(x.numel() // (128 * 16),)](
            x, output, scales, eps, -448.0, 448.0, num_warps=4, num_stages=1,
        )


@triton.jit
def _glm52_masked_swiglu_quant(
    x, output, scales, counts, rows, limit, CLAMP: tl.constexpr,
):
    expert = tl.program_id(2)
    groups = tl.program_id(0) * 4 + tl.arange(0, 4)
    columns = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    valid = tl.minimum(tl.load(counts + expert), rows)
    first = expert.to(tl.int64) * rows
    for row in range(tl.program_id(1), valid, tl.num_programs(1)):
        index = first + row
        src = x + index * 4096 + columns
        gate = tl.load(src).to(tl.float32)
        up = tl.load(src + 2048).to(tl.float32)
        if CLAMP:
            gate = tl.minimum(gate, limit)
            up = tl.maximum(tl.minimum(up, limit), -limit)
        activated = gate / (1.0 + tl.exp(-gate))
        value = up * activated
        maxima = tl.maximum(tl.max(tl.abs(value), axis=1), 1e-10)
        scale = maxima / 448.0
        quantized = tl.clamp(value / scale[:, None], -448.0, 448.0)
        tl.store(output + index * 2048 + columns, quantized.to(output.dtype.element_ty))
        tl.store(scales + index * 16 + groups, scale)


def glm52_masked_swiglu_quant(x, output, scales, counts, limit):
    rows = x.shape[1]
    with torch.musa.device(x.device):
        _glm52_masked_swiglu_quant[(4, min(16, rows), 32)](
            x, output, scales, counts, rows, 0.0 if limit is None else float(limit),
            CLAMP=limit is not None, num_warps=1, num_stages=1,
        )


@triton.jit
def _gate_reciprocal(x):
    inverse = tl.div_rn(1.0, x)
    return inverse * (2.0 - x * inverse)


@triton.jit
def _gate_pick(score, expert, weight, other_score, other_expert, other_weight):
    keep = (score > other_score) | ((score == other_score) & (expert < other_expert))
    return (
        tl.where(keep, score, other_score),
        tl.where(keep, expert, other_expert),
        tl.where(keep, weight, other_weight),
    )


@triton.jit
def _glm52_fused_gate(
    scores, bias, weights, indices, routed_scale,
    TOPK: tl.constexpr, RENORMALIZE: tl.constexpr, APPLY_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, 256)
    logits = tl.load(scores + row * 256 + experts)
    activated = _gate_reciprocal(1.0 + tl.exp2(-logits * 1.4426950408889634))
    remaining = activated + tl.load(bias + experts)
    slots = tl.arange(0, 8)
    selected = tl.zeros((8,), dtype=tl.float32)
    ids = tl.zeros((8,), dtype=tl.int32)
    total = 0.0
    for slot in tl.static_range(8):
        # Carry the unbiased weight with the winner in the same reduction.
        _, expert, weight = tl.reduce((remaining, experts, activated), 0, _gate_pick)
        selected = tl.where(slots == slot, weight, selected)
        ids = tl.where(slots == slot, expert, ids)
        total += weight
        remaining = tl.where(experts == expert, -float("inf"), remaining)
    if RENORMALIZE:
        selected *= _gate_reciprocal(total)
    if APPLY_SCALE:
        selected *= routed_scale
    tl.store(weights + row * TOPK + slots, selected)
    tl.store(indices + row * TOPK + slots, ids)
    if TOPK == 9:
        shared_weight = 1.0 if APPLY_SCALE else 1.0 / routed_scale
        tl.store(weights + row * TOPK + 8, shared_weight)
        tl.store(indices + row * TOPK + 8, 256)


def glm52_fused_gate(scores, bias, topk, routed_scale, renormalize, apply_scale):
    rows = scores.shape[0]
    weights = torch.empty((rows, topk), dtype=torch.float32, device=scores.device)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    with torch.musa.device(scores.device):
        _glm52_fused_gate[(rows,)](
            scores, bias, weights, indices, routed_scale, TOPK=topk,
            RENORMALIZE=renormalize, APPLY_SCALE=apply_scale, num_warps=1,
        )
    return weights, indices


__all__ = [
    "glm52_ep_scatter", "glm52_ep_gather", "glm52_prefill_group_quant",
    "glm52_masked_swiglu_quant", "glm52_fused_gate",
]

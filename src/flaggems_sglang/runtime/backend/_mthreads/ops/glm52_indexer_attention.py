# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MUSA FP8 operators for the GLM-5.2 Indexer and MLA preparation paths."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_indexer_rows(x, output, scales, rows, ROUND_SCALE: tl.constexpr,
                           TILE_ROWS: tl.constexpr):
    r = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    c = tl.arange(0, 128)
    offset = r[:, None] * 128 + c[None, :]
    valid = r < rows
    value = tl.load(x + offset, valid[:, None], other=0).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(value), axis=1), 1.0e-4)
    scale = maximum * (1.0 / 448.0)
    if ROUND_SCALE:
        bits = scale.to(tl.uint32, bitcast=True)
        scale = ((bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    quantized = tl.div_rn(value, scale[:, None])
    quantized = tl.minimum(tl.maximum(quantized, -448.0), 448.0)
    tl.store(output + offset, quantized.to(output.dtype.element_ty), valid[:, None])
    tl.store(scales + r, scale, valid)


def indexer_act_quant(x, scale_fmt):
    rows = x.numel() // 128
    output = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    tile_rows = 8
    with torch.musa.device(x.device):
        _quantize_indexer_rows[(triton.cdiv(rows, tile_rows),)](
            x, output, scales, rows, scale_fmt is not None, tile_rows, num_warps=4,
        )
    return output, scales


@triton.jit
def _quantize_nope_and_rope(
    nope, rope, nope_output, rope_output, table, positions, rows, head,
    NOPE_ROW_STRIDE: tl.constexpr, NOPE_HEAD_STRIDE: tl.constexpr,
    ROPE_ROW_STRIDE: tl.constexpr, ROPE_HEAD_STRIDE: tl.constexpr,
    NOPE_OUT_ROW_STRIDE: tl.constexpr, NOPE_OUT_HEAD_STRIDE: tl.constexpr,
    ROPE_OUT_ROW_STRIDE: tl.constexpr, ROPE_OUT_HEAD_STRIDE: tl.constexpr,
    NEOX: tl.constexpr, TILE_ROWS: tl.constexpr,
):
    r = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    valid = r < rows
    c = tl.arange(0, 512)
    offset = r[:, None] * NOPE_ROW_STRIDE + head * NOPE_HEAD_STRIDE + c[None, :]
    linear = tl.load(nope + offset, valid[:, None], other=0).to(tl.float32)
    linear = tl.minimum(tl.maximum(linear, -448.0), 448.0)
    output = r[:, None] * NOPE_OUT_ROW_STRIDE + head * NOPE_OUT_HEAD_STRIDE + c[None, :]
    tl.store(nope_output + output, linear.to(nope_output.dtype.element_ty), valid[:, None])

    c_rot = tl.arange(0, 64)
    if NEOX:
        swap = c_rot ^ 32
        pair = c_rot % 32
        first = c_rot < 32
    else:
        swap = c_rot ^ 1
        pair = c_rot // 2
        first = (c_rot % 2) == 0
    pos = tl.load(positions + r, valid, other=0).to(tl.int64)
    row_head = r[:, None] * ROPE_ROW_STRIDE + head * ROPE_HEAD_STRIDE
    current = tl.load(rope + row_head + c_rot[None, :], valid[:, None], other=0).to(tl.float32)
    other = tl.load(rope + row_head + swap[None, :], valid[:, None], other=0).to(tl.float32)
    cosine = tl.load(table + pos[:, None] * 64 + pair[None, :], valid[:, None], other=0)
    sine = tl.load(table + pos[:, None] * 64 + pair[None, :] + 32, valid[:, None], other=0)
    # Preserve the pinned MATE kernels' FP32 contraction order before FP8 rounding.
    rotated = tl.where(
        first[None, :],
        tl.fma(current, cosine, -other * sine),
        tl.fma(other, sine, current * cosine),
    )
    rotated = tl.minimum(tl.maximum(rotated, -448.0), 448.0)
    output = r[:, None] * ROPE_OUT_ROW_STRIDE + head * ROPE_OUT_HEAD_STRIDE + c_rot[None, :]
    tl.store(rope_output + output, rotated.to(rope_output.dtype.element_ty), valid[:, None])


@triton.jit
def _mla_qk_rope_and_quantize(
    q_nope, q_rope, k_nope, k_rope, q_output, k_nope_output, k_rope_output,
    table, positions, rows, HEADS: tl.constexpr,
    Q_NOPE_ROW: tl.constexpr, Q_NOPE_HEAD: tl.constexpr,
    Q_ROPE_ROW: tl.constexpr, Q_ROPE_HEAD: tl.constexpr,
    K_NOPE_ROW: tl.constexpr, K_ROPE_ROW: tl.constexpr,
    NEOX: tl.constexpr, TILE_ROWS: tl.constexpr,
):
    head = tl.program_id(1)
    if head < HEADS:
        _quantize_nope_and_rope(
            q_nope, q_rope, q_output, q_output + 512, table, positions, rows, head,
            Q_NOPE_ROW, Q_NOPE_HEAD, Q_ROPE_ROW, Q_ROPE_HEAD,
            HEADS * 576, 576, HEADS * 576, 576, NEOX, TILE_ROWS,
        )
    else:
        _quantize_nope_and_rope(
            k_nope, k_rope, k_nope_output, k_rope_output, table, positions, rows, 0,
            K_NOPE_ROW, 0, K_ROPE_ROW, 0, 512, 0, 64, 0, NEOX, TILE_ROWS,
        )


def mla_qk_rope_and_quantize(q_nope, q_rope, k_nope, k_rope, positions, table, is_neox):
    rows, heads, _ = q_nope.shape
    dtype = torch.float8_e4m3fn
    q = torch.empty((rows, heads, 576), device=q_nope.device, dtype=dtype)
    k_out = torch.empty_like(k_nope, dtype=dtype, memory_format=torch.contiguous_format)
    k_rope_out = torch.empty_like(k_rope, dtype=dtype, memory_format=torch.contiguous_format)
    tile_rows = 4
    with torch.musa.device(q_nope.device):
        _mla_qk_rope_and_quantize[(triton.cdiv(rows, tile_rows), heads + 1)](
            q_nope, q_rope, k_nope, k_rope, q, k_out, k_rope_out, table, positions, rows, heads,
            q_nope.stride(0), q_nope.stride(1), q_rope.stride(0), q_rope.stride(1),
            k_nope.stride(0), k_rope.stride(0), is_neox, tile_rows, num_warps=4,
            enable_fp_fusion=False,
        )
    return q, k_out, k_rope_out


@triton.jit
def _mla_num_blocks(length, TOPK: tl.constexpr):
    return tl.cdiv(tl.maximum(tl.minimum(length, TOPK), 1), 64)


@triton.jit
def _sparse_mla_scheduler(
    lengths, schedule, cumulative_splits, ROWS: tl.constexpr, TOPK: tl.constexpr,
    PARTS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    length = tl.load(lengths + row, row < ROWS, other=0)
    # The MP31 sparse MLA scheduler budgets five extra blocks for each piece.
    total = tl.sum(tl.where(row < ROWS, _mla_num_blocks(length, TOPK) + 5, 0), axis=0)
    payload = tl.cdiv(total, PARTS) + 5
    request = tl.full((), 0, tl.int32)
    block = tl.full((), 0, tl.int32)
    split = tl.full((), 0, tl.int32)
    total_splits = tl.full((), 0, tl.int32)
    tl.store(cumulative_splits, 0)

    for part in range(PARTS):
        offset = part * 8
        tl.store(schedule + offset, request)
        tl.store(schedule + offset + 1, block)
        tl.store(schedule + offset + 4, split)
        left = payload
        while (request < ROWS) & (left > 0):
            request_length = tl.load(lengths + request)
            remaining = _mla_num_blocks(request_length, TOPK) - block
            if left >= remaining + 5:
                total_splits += split + 1
                tl.store(cumulative_splits + request + 1, total_splits)
                left -= remaining + 5
                request += 1
                block = 0
                split = 0
            else:
                assigned = tl.maximum(left - 5, 0)
                block += assigned
                split += (assigned > 0).to(tl.int32)
                left = 0
        last_request = tl.where(block > 0, request, request - 1)
        previous_length = tl.load(lengths + last_request, last_request >= 0, other=0)
        last_block = tl.where(block > 0, block, _mla_num_blocks(previous_length, TOPK))
        tl.store(schedule + offset + 2, last_request)
        tl.store(schedule + offset + 3, last_block)


def sparse_mla_scheduler(lengths, topk, schedule, cumulative_splits):
    rows = lengths.numel()
    with torch.musa.device(lengths.device):
        _sparse_mla_scheduler[(1,)](
            lengths, schedule, cumulative_splits, rows, topk, schedule.shape[0],
            triton.next_power_of_2(rows), num_warps=4,
        )


__all__ = ["indexer_act_quant", "mla_qk_rope_and_quantize", "sparse_mla_scheduler"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
"""qsa_sparse_paged_attention; adapted from FlagGems-vllm PR #455 dependencies.

Source: flagos-ai/FlagGems-vllm@f775b37f3066e2935742d26c7592a5dd55499159.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime import device as runtime_device
from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)

_QSA_SPLIT_ALLOWED = (1, 2, 4, 8, 16, 32)


def _is_triton_device(*tensors: torch.Tensor) -> bool:
    """Return true for same-device accelerator tensors accepted by Triton."""

    return bool(
        tensors
        and len({tensor.device for tensor in tensors}) == 1
        and all(
            tensor.device.type not in ("cpu", "meta") for tensor in tensors
        )
    )


def qsa_sparse_triton_launch_config(
    device: torch.device,
) -> tuple[int, int, int]:
    """Return the measured sparse-QSA config, guarded by GPU architecture.

    ``(64, 8, 3)`` is validated on SM90 H100/H200 shapes.  Every other
    NVIDIA architecture and every non-NVIDIA accelerator keeps the original
    conservative Triton configuration until it has its own benchmark.
    """

    if device.type == "musa":
        # Measured on MTT S5000: (64, 4, 1) is 5.7x-7.7x faster than (16, 4, 2)
        # for split-KV sparse QSA decode (N=16..64, Hq=12, Hkv=1, D=256).
        return 64, 4, 1
    if runtime_device.vendor_name != "nvidia" or device.type != "cuda":
        return 16, 4, 2
    try:
        if torch.cuda.get_device_capability(device) == (9, 0):
            return 64, 8, 3
    except (AssertionError, RuntimeError):
        # No usable capability query: retain the conservative launch config.
        pass
    return 16, 4, 2


@triton.jit(
    do_not_specialize=(
        "num_rows",
        "num_requests",
        "TOPK",
        "stride_indices_row",
        "stride_table_req",
        "PAGE_TABLE_WIDTH",
    )
)
def _qsa_sparse_paged_gqa_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    gate_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_indices_row,
    stride_indices_column,
    stride_table_req,
    stride_table_page,
    stride_token_to_req,
    stride_gate_row,
    stride_gate_head,
    stride_gate_dim,
    stride_output_row,
    stride_output_head,
    stride_output_dim,
    num_rows,
    num_cache_blocks,
    num_requests,
    softmax_scale,
    TOPK,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_GATE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row * stride_token_to_req)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :] * stride_q_dim,
        mask=(head_offsets[:, None] < GROUP_SIZE)
        & (dim_offsets[None, :] < HEAD_DIM),
        other=0.0,
    )
    query = (query * softmax_scale * 1.4426950408889634).to(query.dtype)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    column_offsets = tl.arange(0, BLOCK_N)

    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    bt_base = block_table_ptr + safe_request * stride_table_req
    k_base = k_cache_ptr + kv_head * stride_k_head
    v_base = v_cache_ptr + kv_head * stride_v_head
    req_ok = (row < num_rows) & (request >= 0) & (request < num_requests)
    d_ok = dim_offsets < HEAD_DIM

    for start in tl.range(0, TOPK, BLOCK_N):
        columns = start + column_offsets
        logical_token = tl.load(
            indices_ptr
            + row * stride_indices_row
            + columns * stride_indices_column,
            mask=columns < TOPK,
            other=-1,
        )
        if PAGE_SIZE == 1:
            logical_page = tl.maximum(logical_token, 0)
            valid = (
                req_ok
                & (logical_token >= 0)
                & (logical_page < PAGE_TABLE_WIDTH)
            )
            physical_page = tl.load(
                bt_base
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
                * stride_table_page,
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys_nd = tl.load(
                k_base
                + safe_page[:, None] * stride_k_block
                + dim_offsets[None, :] * stride_k_dim,
                mask=valid[:, None] & d_ok[None, :],
                other=0.0,
            )
        else:
            logical_page = tl.maximum(logical_token, 0) // PAGE_SIZE
            page_offset = tl.maximum(logical_token, 0) % PAGE_SIZE
            valid = (
                req_ok
                & (logical_token >= 0)
                & (logical_page < PAGE_TABLE_WIDTH)
            )
            physical_page = tl.load(
                bt_base
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
                * stride_table_page,
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys_nd = tl.load(
                k_base
                + safe_page[:, None] * stride_k_block
                + page_offset[:, None] * stride_k_token
                + dim_offsets[None, :] * stride_k_dim,
                mask=valid[:, None] & d_ok[None, :],
                other=0.0,
            )
        scores = tl.dot(query, tl.trans(keys_nd))
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if PAGE_SIZE == 1:
            values = tl.load(
                v_base
                + safe_page[:, None] * stride_v_block
                + dim_offsets[None, :] * stride_v_dim,
                mask=valid[:, None] & d_ok[None, :],
                other=0.0,
            )
        else:
            values = tl.load(
                v_base
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + dim_offsets[None, :] * stride_v_dim,
                mask=valid[:, None] & d_ok[None, :],
                other=0.0,
            )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    output = tl.where(
        normalizer[:, None] > 0,
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    if APPLY_GATE:
        gate = tl.load(
            gate_ptr
            + row * stride_gate_row
            + (first_head + head_offsets[:, None]) * stride_gate_head
            + dim_offsets[None, :] * stride_gate_dim,
            mask=(row < num_rows)
            & (head_offsets[:, None] < GROUP_SIZE)
            & (dim_offsets[None, :] < HEAD_DIM),
            other=0.0,
        )
        # Preserve the unfused input-dtype rounding points for attention,
        # sigmoid and the product before o_proj consumes the output.
        output = (
            output.to(gate_ptr.dtype.element_ty)
            * tl.sigmoid(gate.to(tl.float32)).to(gate_ptr.dtype.element_ty)
        ).to(gate_ptr.dtype.element_ty)
    tl.store(
        output_ptr
        + row * stride_output_row
        + (first_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :] * stride_output_dim,
        output,
        mask=(row < num_rows)
        & (head_offsets[:, None] < GROUP_SIZE)
        & (dim_offsets[None, :] < HEAD_DIM),
    )


@triton.jit(
    do_not_specialize=(
        "num_rows",
        "num_requests",
        "TOPK",
        "SPLIT_TOPK",
        "stride_indices_row",
        "stride_table_req",
        "PAGE_TABLE_WIDTH",
    )
)
def _qsa_sparse_paged_gqa_split_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_indices_row,
    stride_indices_column,
    stride_table_req,
    stride_table_page,
    stride_token_to_req,
    stride_partial_output_row,
    stride_partial_output_head,
    stride_partial_output_split,
    stride_partial_output_dim,
    stride_partial_max_row,
    stride_partial_max_head,
    stride_partial_max_split,
    stride_partial_sum_row,
    stride_partial_sum_head,
    stride_partial_sum_split,
    num_rows,
    num_cache_blocks,
    num_requests,
    softmax_scale,
    TOPK,
    SPLIT_TOPK,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Compute one contiguous TopK split into FP32 partials.

    The split axis is deliberately part of the launch grid, so every program
    locates its own token range from ``program_id(2)``.  No host-side index
    expansion or reduction metadata is needed during graph replay.
    """

    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row * stride_token_to_req)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :] * stride_q_dim,
        mask=(head_offsets[:, None] < GROUP_SIZE)
        & (dim_offsets[None, :] < HEAD_DIM),
        other=0.0,
    )
    # Preserve the single-kernel path's BF16 query scaling/rounding point.
    query = (query * softmax_scale * 1.4426950408889634).to(query.dtype)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    column_offsets = tl.arange(0, BLOCK_N)
    split_start = split * SPLIT_TOPK
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    bt_base = block_table_ptr + safe_request * stride_table_req
    k_base = k_cache_ptr + kv_head * stride_k_head
    v_base = v_cache_ptr + kv_head * stride_v_head
    req_ok = (row < num_rows) & (request >= 0) & (request < num_requests)
    d_ok = dim_offsets < HEAD_DIM

    for start in tl.range(0, SPLIT_TOPK, BLOCK_N):
        columns = split_start + start + column_offsets
        valid_column = (columns < TOPK) & (start + column_offsets < SPLIT_TOPK)
        logical_token = tl.load(
            indices_ptr
            + row * stride_indices_row
            + columns * stride_indices_column,
            mask=valid_column,
            other=-1,
        )
        if tl.max(logical_token, axis=0) >= 0:
            if PAGE_SIZE == 1:
                logical_page = tl.maximum(logical_token, 0)
                valid = (
                    req_ok
                    & valid_column
                    & (logical_token >= 0)
                    & (logical_page < PAGE_TABLE_WIDTH)
                )
                safe_logical_page = tl.minimum(
                    logical_page, PAGE_TABLE_WIDTH - 1
                )
                physical_page = tl.load(
                    bt_base + safe_logical_page * stride_table_page,
                    mask=valid,
                    other=-1,
                )
                valid &= (physical_page >= 0) & (
                    physical_page < num_cache_blocks
                )
                safe_page = tl.maximum(physical_page, 0).to(tl.int64)
                keys_nd = tl.load(
                    k_base
                    + safe_page[:, None] * stride_k_block
                    + dim_offsets[None, :] * stride_k_dim,
                    mask=valid[:, None] & d_ok[None, :],
                    other=0.0,
                )
            else:
                logical_page = tl.maximum(logical_token, 0) // PAGE_SIZE
                page_offset = tl.maximum(logical_token, 0) % PAGE_SIZE
                valid = (
                    req_ok
                    & valid_column
                    & (logical_token >= 0)
                    & (logical_page < PAGE_TABLE_WIDTH)
                )
                safe_logical_page = tl.minimum(
                    logical_page, PAGE_TABLE_WIDTH - 1
                )
                physical_page = tl.load(
                    bt_base + safe_logical_page * stride_table_page,
                    mask=valid,
                    other=-1,
                )
                valid &= (physical_page >= 0) & (
                    physical_page < num_cache_blocks
                )
                safe_page = tl.maximum(physical_page, 0).to(tl.int64)
                keys_nd = tl.load(
                    k_base
                    + safe_page[:, None] * stride_k_block
                    + page_offset[:, None] * stride_k_token
                    + dim_offsets[None, :] * stride_k_dim,
                    mask=valid[:, None] & d_ok[None, :],
                    other=0.0,
                )
            scores = tl.dot(query, tl.trans(keys_nd))
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            if PAGE_SIZE == 1:
                values = tl.load(
                    v_base
                    + safe_page[:, None] * stride_v_block
                    + dim_offsets[None, :] * stride_v_dim,
                    mask=valid[:, None] & d_ok[None, :],
                    other=0.0,
                )
            else:
                values = tl.load(
                    v_base
                    + safe_page[:, None] * stride_v_block
                    + page_offset[:, None] * stride_v_token
                    + dim_offsets[None, :] * stride_v_dim,
                    mask=valid[:, None] & d_ok[None, :],
                    other=0.0,
                )
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    query_heads = first_head + head_offsets
    max_offsets = (
        row * stride_partial_max_row
        + query_heads * stride_partial_max_head
        + split * stride_partial_max_split
    )
    sum_offsets = (
        row * stride_partial_sum_row
        + query_heads * stride_partial_sum_head
        + split * stride_partial_sum_split
    )
    stat_mask = (row < num_rows) & (head_offsets < GROUP_SIZE)
    tl.store(partial_max_ptr + max_offsets, max_value, mask=stat_mask)
    tl.store(partial_sum_ptr + sum_offsets, normalizer, mask=stat_mask)
    output_offsets = (
        row * stride_partial_output_row
        + query_heads[:, None] * stride_partial_output_head
        + split * stride_partial_output_split
        + dim_offsets[None, :] * stride_partial_output_dim
    )
    tl.store(
        partial_output_ptr + output_offsets,
        accumulator,
        mask=stat_mask[:, None] & (dim_offsets[None, :] < HEAD_DIM),
    )


@triton.jit
def _qsa_sparse_paged_gqa_split_reduce_kernel(
    partial_output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    gate_ptr,
    output_ptr,
    stride_partial_output_row,
    stride_partial_output_head,
    stride_partial_output_split,
    stride_partial_output_dim,
    stride_partial_max_row,
    stride_partial_max_head,
    stride_partial_max_split,
    stride_partial_sum_row,
    stride_partial_sum_head,
    stride_partial_sum_split,
    stride_gate_row,
    stride_gate_head,
    stride_gate_dim,
    stride_output_row,
    stride_output_head,
    stride_output_dim,
    num_rows,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_GATE: tl.constexpr,
) -> None:
    """Stable FP32 merge and BF16 output-gate epilogue."""

    row = tl.program_id(0)
    query_head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_S)
    dim_offsets = tl.arange(0, BLOCK_D)
    split_mask = split_offsets < NUM_SPLITS
    max_offsets = (
        row * stride_partial_max_row
        + query_head * stride_partial_max_head
        + split_offsets * stride_partial_max_split
    )
    sum_offsets = (
        row * stride_partial_sum_row
        + query_head * stride_partial_sum_head
        + split_offsets * stride_partial_sum_split
    )
    partial_max = tl.load(
        partial_max_ptr + max_offsets, mask=split_mask, other=-1.0e20
    )
    partial_sum = tl.load(
        partial_sum_ptr + sum_offsets, mask=split_mask, other=0.0
    )
    global_max = tl.max(partial_max, axis=0)
    split_scale = tl.math.exp2(partial_max - global_max)
    denominator = tl.sum(partial_sum * split_scale, axis=0)
    partial_offsets = (
        row * stride_partial_output_row
        + query_head * stride_partial_output_head
        + split_offsets[:, None] * stride_partial_output_split
        + dim_offsets[None, :] * stride_partial_output_dim
    )
    partial_output = tl.load(
        partial_output_ptr + partial_offsets,
        mask=split_mask[:, None] & (dim_offsets[None, :] < HEAD_DIM),
        other=0.0,
    )
    numerator = tl.sum(partial_output * split_scale[:, None], axis=0)
    output = tl.where(denominator > 0, numerator / denominator, 0.0)
    if APPLY_GATE:
        gate = tl.load(
            gate_ptr
            + row * stride_gate_row
            + query_head * stride_gate_head
            + dim_offsets * stride_gate_dim,
            mask=(row < num_rows)
            & (query_head < NUM_QUERY_HEADS)
            & (dim_offsets < HEAD_DIM),
            other=0.0,
        )
        # Match the single-kernel input-dtype rounding points.
        output = (
            output.to(gate_ptr.dtype.element_ty)
            * tl.sigmoid(gate.to(tl.float32)).to(gate_ptr.dtype.element_ty)
        ).to(gate_ptr.dtype.element_ty)
    tl.store(
        output_ptr
        + row * stride_output_row
        + query_head * stride_output_head
        + dim_offsets * stride_output_dim,
        output,
        mask=(row < num_rows)
        & (query_head < NUM_QUERY_HEADS)
        & (dim_offsets < HEAD_DIM),
    )


def _qsa_sparse_paged_attention_split(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    partial_output: torch.Tensor,
    partial_max: torch.Tensor,
    partial_sum: torch.Tensor,
    *,
    num_splits: int,
    softmax_scale: float | None,
    out: torch.Tensor,
    gate: torch.Tensor | None,
    min_block_m: int = 8,
    launch_config: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Run graph-safe split-TopK sparse attention with caller partials."""

    if num_splits not in _QSA_SPLIT_ALLOWED[1:]:
        raise ValueError(
            "QSA split count must be a power of two from 2 through 32"
        )
    expected_output = (q.shape[0], q.shape[1], num_splits, q.shape[2])
    expected_stats = (q.shape[0], q.shape[1], num_splits)
    if (
        partial_output.shape != expected_output
        or partial_output.dtype != torch.float32
    ):
        raise ValueError(
            "split QSA partial output workspace has an invalid layout"
        )
    if (
        partial_max.shape != expected_stats
        or partial_max.dtype != torch.float32
    ):
        raise ValueError(
            "split QSA partial max workspace has an invalid layout"
        )
    if (
        partial_sum.shape != expected_stats
        or partial_sum.dtype != torch.float32
    ):
        raise ValueError(
            "split QSA partial sum workspace has an invalid layout"
        )
    if out.shape != q.shape:
        raise ValueError("split QSA output must match its query")
    if partial_output.device != q.device or partial_max.device != q.device:
        raise ValueError("split QSA workspace must share the query device")
    if partial_sum.device != q.device:
        raise ValueError("split QSA workspace must share the query device")

    scale = q.shape[2] ** -0.5 if softmax_scale is None else softmax_scale
    group_size = q.shape[1] // k_cache.shape[2]
    block_m = max(min_block_m, triton.next_power_of_2(group_size))
    block_d = max(16, triton.next_power_of_2(q.shape[2]))
    block_n, num_warps, num_stages = (
        launch_config or qsa_sparse_triton_launch_config(q.device)
    )
    split_topk = triton.cdiv(logical_indices.shape[1], num_splits)
    if (
        launch_config is None
        and q.device.type == "musa"
        and k_cache.shape[1] > 1
        and split_topk >= 128
    ):
        block_n, num_warps, num_stages = 128, 4, 1
    musa_opts = musa_lowering_options(
        q.device,
        exp2_vector_width=4,
        exp2_native=True,
        local_max_vector_width=4,
        fp32_vector_width=4,
        lower_dead_tied_register_fences=True,
    )
    _qsa_sparse_paged_gqa_split_kernel[
        (q.shape[0], k_cache.shape[2], num_splits)
    ](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_max,
        partial_sum,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        logical_indices.stride(0),
        logical_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        token_to_req.stride(0),
        partial_output.stride(0),
        partial_output.stride(1),
        partial_output.stride(2),
        partial_output.stride(3),
        partial_max.stride(0),
        partial_max.stride(1),
        partial_max.stride(2),
        partial_sum.stride(0),
        partial_sum.stride(1),
        partial_sum.stride(2),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        float(scale),
        TOPK=logical_indices.shape[1],
        SPLIT_TOPK=split_topk,
        NUM_SPLITS=num_splits,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        NUM_KV_HEADS=k_cache.shape[2],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
        **musa_opts,
    )
    _qsa_sparse_paged_gqa_split_reduce_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_max,
        partial_sum,
        gate if gate is not None else out,
        out,
        partial_output.stride(0),
        partial_output.stride(1),
        partial_output.stride(2),
        partial_output.stride(3),
        partial_max.stride(0),
        partial_max.stride(1),
        partial_max.stride(2),
        partial_sum.stride(0),
        partial_sum.stride(1),
        partial_sum.stride(2),
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        gate.stride(2) if gate is not None else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q.shape[0],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        HEAD_DIM=q.shape[2],
        BLOCK_S=triton.next_power_of_2(num_splits),
        BLOCK_D=block_d,
        APPLY_GATE=gate is not None,
        num_warps=4,
        num_stages=2,
    )
    return out


def _qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    split_workspace: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    ) = None,
    *,
    min_block_m: int = 8,
    launch_config: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 K/V caches.

    ``split_workspace`` is optional so existing callers keep the ABI.  A
    caller-provided workspace enables the split path; otherwise the single
    kernel runs without temporary allocations. Graph ownership stays external.
    Request mappings and each workspace tensor use their own strides.
    """

    if not _is_triton_device(q):
        raise NotImplementedError(
            "paged QSA sparse attention requires an accelerator Triton backend"
        )
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError(
            "QSA sparse attention cache and block table must be nonempty"
        )
    if logical_indices.shape[1] <= 0:
        raise ValueError(
            "QSA sparse attention requires a positive selection width"
        )
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError(
            "QSA sparse attention requires valid grouped-query heads"
        )
    scale = q.shape[2] ** -0.5 if softmax_scale is None else softmax_scale
    if scale <= 0:
        raise ValueError("QSA softmax scale must be positive")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    if gate is not None and gate.shape != q.shape:
        raise ValueError("QSA output gate must match its query")
    if gate is not None and gate.dtype != q.dtype:
        raise ValueError("QSA output gate must match its query dtype")
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    # Vendor wrappers may raise the dot-tile floor without duplicating kernels.
    block_m = max(min_block_m, triton.next_power_of_2(group_size))
    block_d = max(16, triton.next_power_of_2(q.shape[2]))
    block_n, num_warps, num_stages = (
        launch_config or qsa_sparse_triton_launch_config(q.device)
    )
    num_splits = (
        split_workspace[0].shape[2] if split_workspace is not None else 1
    )
    if num_splits > 1:
        return _qsa_sparse_paged_attention_split(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            *split_workspace,
            num_splits=num_splits,
            softmax_scale=scale,
            out=out,
            gate=gate,
            min_block_m=min_block_m,
            launch_config=launch_config,
        )
    _qsa_sparse_paged_gqa_kernel[(q.shape[0], k_cache.shape[2])](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        gate if gate is not None else out,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        logical_indices.stride(0),
        logical_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        token_to_req.stride(0),
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        gate.stride(2) if gate is not None else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        float(scale),
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        NUM_KV_HEADS=k_cache.shape[2],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        APPLY_GATE=gate is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    split_workspace: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    ) = None,
) -> torch.Tensor:
    """Run paged sparse QSA with the generic eight-row minimum dot tile."""
    return _qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        softmax_scale,
        out,
        gate,
        split_workspace,
    )


@triton.jit(do_not_specialize=["stride_mask_grp", "num_rows", "max_blocks"])
def _qsa_build_union_mask_kernel(
    logical_indices_ptr,
    mask_ptr,
    stride_li_row,
    stride_li_col,
    stride_mask_grp,
    num_rows,
    max_blocks,
    TOPK: tl.constexpr,
    G: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    NUM_STRIDED: tl.constexpr,
    STRIDED_BLOCK: tl.constexpr,
) -> None:
    """Build per-group G-bit block mask from expanded logical_indices."""
    grp = tl.program_id(0)
    c = tl.arange(0, STRIDED_BLOCK)
    col = c * COMPRESS_RATIO
    col_ok = (c < NUM_STRIDED) & (col < TOPK)
    mask_row_base = mask_ptr + grp * stride_mask_grp
    for q_local in tl.static_range(0, G):
        row = grp * G + q_local
        if row < num_rows:
            tok = tl.load(
                logical_indices_ptr
                + row * stride_li_row
                + col * stride_li_col,
                mask=col_ok,
                other=-1,
            )
            blk = tok // COMPRESS_RATIO
            valid = col_ok & (tok >= 0) & (blk >= 0) & (blk < max_blocks)
            # The strided indices within each row name distinct blocks.
            addr = mask_row_base + tl.where(valid, blk, 0)
            prev = tl.load(addr, mask=valid, other=0)
            bit = tl.full((), 1 << q_local, tl.int32)
            tl.store(addr, prev | bit, mask=valid)
        if q_local + 1 < G:
            # A later row can update the same block from a different lane.
            tl.debug_barrier()


@triton.jit(
    do_not_specialize=[
        "stride_mask_grp",
        "stride_u_grp",
        "max_blocks",
        "MAX_UNION",
    ]
)
def _qsa_compact_union_list_kernel(
    mask_ptr,
    u_blocks_ptr,
    u_masks_ptr,
    u_counts_ptr,
    stride_mask_grp,
    stride_u_grp,
    max_blocks,
    MAX_UNION,
    BLOCK: tl.constexpr,
) -> None:
    """Compact non-zero entries of each group's mask into a dense list."""
    grp = tl.program_id(0)
    write_pos = tl.full((), 0, dtype=tl.int32)
    pos = 0
    while pos < max_blocks:
        offs = pos + tl.arange(0, BLOCK)
        m = offs < max_blocks
        bits = tl.load(
            mask_ptr + grp * stride_mask_grp + offs, mask=m, other=0
        )
        nz = m & (bits != 0)
        cnt = tl.sum(nz.to(tl.int32), axis=0)
        if cnt > 0:
            slot = write_pos + tl.cumsum(nz.to(tl.int32), axis=0) - 1
            ok = nz & (slot < MAX_UNION)
            tl.store(
                u_blocks_ptr + grp * stride_u_grp + slot,
                offs.to(tl.int32),
                mask=ok,
            )
            tl.store(
                u_masks_ptr + grp * stride_u_grp + slot,
                bits,
                mask=ok,
            )
            write_pos += cnt
        pos += BLOCK
    tl.store(u_counts_ptr + grp, tl.minimum(write_pos, MAX_UNION))


@triton.jit(
    do_not_specialize=[
        "stride_u_grp",
        "num_rows",
        "num_pages",
        "req_id",
        "q_pos_start",
        "seq_len",
        "PAGE_TABLE_WIDTH",
    ]
)
def _qsa_union_qpacked_paged_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    u_blocks_ptr,
    u_masks_ptr,
    u_counts_ptr,
    gate_ptr,
    out_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_page,
    stride_k_slot,
    stride_k_head,
    stride_k_dim,
    stride_v_page,
    stride_v_slot,
    stride_v_head,
    stride_v_dim,
    stride_bt_req,
    stride_bt_page,
    stride_u_grp,
    stride_g_row,
    stride_g_head,
    stride_g_dim,
    stride_o_row,
    stride_o_head,
    stride_o_dim,
    num_rows,
    num_pages,
    req_id,
    q_pos_start,
    seq_len,
    qk_scale,
    PAGE_TABLE_WIDTH,
    PAGE_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_SPLITS: tl.constexpr,
    SUB_GROUP_SIZE: tl.constexpr,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_B: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_GATE: tl.constexpr,
) -> None:
    """Exact Q-packed paged sparse attention over each group's union blocks."""
    grp = tl.program_id(0)
    pid1 = tl.program_id(1)
    kv_head = pid1 // HEAD_SPLITS
    head_split = pid1 % HEAD_SPLITS
    q_base = grp * G

    m_offs = tl.arange(0, BLOCK_M)
    q_local = m_offs // SUB_GROUP_SIZE
    h_local = m_offs % SUB_GROUP_SIZE
    q_row = q_base + q_local
    m_valid = (q_local < G) & (q_row < num_rows)
    q_head = kv_head * GROUP_SIZE + head_split * SUB_GROUP_SIZE + h_local
    q_pos = q_pos_start + q_row
    q_bit = (1 << tl.minimum(q_local, 30)).to(tl.int32)
    d_offs = tl.arange(0, BLOCK_D)
    d_valid = d_offs < HEAD_DIM

    safe_q_row = tl.minimum(q_row, num_rows - 1)
    q_vals = tl.load(
        q_ptr
        + safe_q_row[:, None] * stride_q_row
        + q_head[:, None] * stride_q_head
        + d_offs[None, :] * stride_q_dim,
        mask=m_valid[:, None] & d_valid[None, :],
        other=0.0,
    )

    u_cnt = tl.load(u_counts_ptr + grp)
    max_val = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    norm = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    sub_offs = tl.arange(0, BLOCK_B * COMPRESS_RATIO)
    sub_b = sub_offs // COMPRESS_RATIO
    sub_r = sub_offs % COMPRESS_RATIO

    bt_base = block_table_ptr + req_id * stride_bt_req
    k_head_base = k_cache_ptr + kv_head * stride_k_head
    v_head_base = v_cache_ptr + kv_head * stride_v_head

    for start in range(0, u_cnt, BLOCK_B):
        cur_sub_b = start + sub_b
        s_ok = cur_sub_b < u_cnt
        blk_id = tl.load(
            u_blocks_ptr + grp * stride_u_grp + cur_sub_b, mask=s_ok, other=0
        )
        blk_msk = tl.load(
            u_masks_ptr + grp * stride_u_grp + cur_sub_b, mask=s_ok, other=0
        )
        tok_pos = blk_id * COMPRESS_RATIO + sub_r
        if PAGE_SIZE == 1:
            lp = tok_pos
            t_in = s_ok & (tok_pos < seq_len) & (lp < PAGE_TABLE_WIDTH)
            pp = tl.load(
                bt_base + tl.where(t_in, lp, 0) * stride_bt_page,
                mask=t_in,
                other=-1,
            )
            kv_ok = t_in & (pp >= 0) & (pp < num_pages)
            sp = tl.maximum(pp, 0).to(tl.int64)
            keys_nd = tl.load(
                k_head_base
                + sp[:, None] * stride_k_page
                + d_offs[None, :] * stride_k_dim,
                mask=kv_ok[:, None] & d_valid[None, :],
                other=0.0,
            )
        else:
            lp = tok_pos // PAGE_SIZE
            po = tok_pos % PAGE_SIZE
            t_in = s_ok & (tok_pos < seq_len) & (lp < PAGE_TABLE_WIDTH)
            pp = tl.load(
                bt_base + tl.where(t_in, lp, 0) * stride_bt_page,
                mask=t_in,
                other=-1,
            )
            kv_ok = t_in & (pp >= 0) & (pp < num_pages)
            sp = tl.maximum(pp, 0).to(tl.int64)
            spo = tl.where(kv_ok, po, 0).to(tl.int64)
            keys_nd = tl.load(
                k_head_base
                + sp[:, None] * stride_k_page
                + spo[:, None] * stride_k_slot
                + d_offs[None, :] * stride_k_dim,
                mask=kv_ok[:, None] & d_valid[None, :],
                other=0.0,
            )

        scores = tl.dot(q_vals, tl.trans(keys_nd)) * qk_scale
        sel = (
            m_valid[:, None]
            & kv_ok[None, :]
            & ((q_bit[:, None] & blk_msk[None, :]) != 0)
            & (tok_pos[None, :] <= q_pos[:, None])
        )
        scores = tl.where(sel, scores, -float("inf"))

        nmax = tl.maximum(max_val, tl.max(scores, axis=1))
        safe_nmax = tl.where(nmax == -float("inf"), 0.0, nmax)
        safe_diff = tl.where(nmax == -float("inf"), 0.0, max_val - nmax)
        alpha = tl.math.exp2(safe_diff)
        probs = tl.where(sel, tl.math.exp2(scores - safe_nmax[:, None]), 0.0)

        # Load V after K is dead to halve peak live registers and avoid spills.
        if PAGE_SIZE == 1:
            vals = tl.load(
                v_head_base
                + sp[:, None] * stride_v_page
                + d_offs[None, :] * stride_v_dim,
                mask=kv_ok[:, None] & d_valid[None, :],
                other=0.0,
            )
        else:
            vals = tl.load(
                v_head_base
                + sp[:, None] * stride_v_page
                + spo[:, None] * stride_v_slot
                + d_offs[None, :] * stride_v_dim,
                mask=kv_ok[:, None] & d_valid[None, :],
                other=0.0,
            )

        acc = acc * alpha[:, None]
        acc = tl.dot(probs.to(vals.dtype), vals, acc)
        norm = norm * alpha + tl.sum(probs, axis=1)
        max_val = nmax

    inv_norm = tl.where(norm > 0.0, 1.0 / norm, 0.0)
    out_vals = acc * inv_norm[:, None]
    if APPLY_GATE:
        gate_vals = tl.load(
            gate_ptr
            + safe_q_row[:, None] * stride_g_row
            + q_head[:, None] * stride_g_head
            + d_offs[None, :] * stride_g_dim,
            mask=m_valid[:, None] & d_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        out_vals = out_vals * tl.sigmoid(gate_vals)
    tl.store(
        out_ptr
        + safe_q_row[:, None] * stride_o_row
        + q_head[:, None] * stride_o_head
        + d_offs[None, :] * stride_o_dim,
        out_vals.to(out_ptr.dtype.element_ty),
        mask=m_valid[:, None] & d_valid[None, :],
    )


def qsa_sparse_paged_prefill_union(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    req_id: int,
    q_pos_start: int,
    seq_len: int,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    compress_ratio: int = 4,
) -> torch.Tensor:
    """Exact Q-packed union-block paged sparse attention for prefill."""
    num_rows = q.shape[0]
    if out is None:
        out = torch.empty_like(q)
    if num_rows == 0:
        return out
    num_q_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    group_size = num_q_heads // num_kv_heads
    head_dim = q.shape[2]
    block_d = triton.next_power_of_2(head_dim)
    scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else (1.0 / (head_dim**0.5))
    )
    qk_scale = scale * 1.4426950408889634

    # Pack G queries * SUB_GROUP_SIZE heads into BLOCK_M=32.
    # For large GQA ratios (e.g., GROUP_SIZE=12 under DP4 attn_tp=2), splitting
    # Q heads across program_id(1) increases queries packed per BLOCK_M tile
    # (e.g. 2x6 -> G=5, 30/32 active instead of G=2, 24/32 active) and shares
    # the union-mask build across splits.
    block_m = 32
    head_splits = 1
    sub_group_size = group_size
    if group_size > 6:
        for cand in (2, 4):
            if group_size % cand == 0 and (group_size // cand) <= 6:
                head_splits = cand
                sub_group_size = group_size // cand
                break
    g_queries = max(1, min(31, block_m // sub_group_size))
    num_groups = triton.cdiv(num_rows, g_queries)
    max_blocks = max(1, (seq_len + compress_ratio - 1) // compress_ratio)
    topk = logical_indices.shape[1]
    num_strided = (topk + compress_ratio - 1) // compress_ratio
    strided_block = triton.next_power_of_2(num_strided)
    max_union = min(max_blocks, g_queries * num_strided)

    musa_opts = musa_lowering_options(
        q.device,
        exp2_vector_width=4,
        exp2_native=True,
        local_max_vector_width=4,
        fp32_vector_width=4,
        lower_dead_tied_register_fences=True,
    )

    # On long low-overlap prompts (random-ids at 16K/64K), probe 128 groups
    # sample of G=5 union size first (~0.03 ms). When mean union exceeds 1000
    # blocks, jump directly to G=2 with head_splits=1, BLOCK_B=16, num_warps=8
    # (skipping the redundant full G=5 union build while keeping 2 CTA/SM
    # latency hiding over non-contiguous paged KV caches).
    block_b = (
        8  # 8 * 4 = 32 KV tokens per tile; keeps SMEM <= 48KB for 2 CTA/SM
    )
    attn_num_warps = 4
    if (
        q.device.type == "musa"
        and head_splits == 2
        and group_size == 12
        and g_queries == 5
        and num_rows >= 4096
        and max_blocks >= 4096
    ):
        sample_groups = min(num_groups, 128)
        sample_rows = min(num_rows, sample_groups * g_queries)
        sample_start = max(0, (num_rows - sample_rows) // 2)
        sample_idx = logical_indices[sample_start : sample_start + sample_rows]
        sample_mask = torch.zeros(
            (sample_groups, max_blocks), dtype=torch.int32, device=q.device
        )
        _qsa_build_union_mask_kernel[(sample_groups,)](
            sample_idx,
            sample_mask,
            sample_idx.stride(0),
            sample_idx.stride(1),
            sample_mask.stride(0),
            sample_rows,
            max_blocks,
            TOPK=topk,
            G=g_queries,
            COMPRESS_RATIO=compress_ratio,
            NUM_STRIDED=num_strided,
            STRIDED_BLOCK=strided_block,
            num_warps=4,
        )
        mean_union = float((sample_mask != 0).sum(dim=1).float().mean().item())
        del sample_mask
        if mean_union > 1000.0:
            head_splits = 1
            sub_group_size = group_size
            g_queries = 2
            num_groups = triton.cdiv(num_rows, g_queries)
            max_union = min(max_blocks, g_queries * num_strided)
            block_b = 16
            attn_num_warps = 8

    union_mask = torch.zeros(
        (num_groups, max_blocks), dtype=torch.int32, device=q.device
    )
    _qsa_build_union_mask_kernel[(num_groups,)](
        logical_indices,
        union_mask,
        logical_indices.stride(0),
        logical_indices.stride(1),
        union_mask.stride(0),
        num_rows,
        max_blocks,
        TOPK=topk,
        G=g_queries,
        COMPRESS_RATIO=compress_ratio,
        NUM_STRIDED=num_strided,
        STRIDED_BLOCK=strided_block,
        num_warps=4,
    )

    u_blocks = torch.empty(
        (num_groups, max_union), dtype=torch.int32, device=q.device
    )
    u_masks = torch.empty(
        (num_groups, max_union), dtype=torch.int32, device=q.device
    )
    u_counts = torch.empty((num_groups,), dtype=torch.int32, device=q.device)
    _qsa_compact_union_list_kernel[(num_groups,)](
        union_mask,
        u_blocks,
        u_masks,
        u_counts,
        union_mask.stride(0),
        u_blocks.stride(0),
        max_blocks,
        max_union,
        BLOCK=1024,
        num_warps=4,
    )

    _qsa_union_qpacked_paged_attn_kernel[
        (num_groups, num_kv_heads * head_splits)
    ](
        q,
        k_cache,
        v_cache,
        block_table,
        u_blocks,
        u_masks,
        u_counts,
        gate if gate is not None else out,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        block_table.stride(0),
        block_table.stride(1),
        u_blocks.stride(0),
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        gate.stride(2) if gate is not None else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_rows,
        k_cache.shape[0],
        int(req_id),
        int(q_pos_start),
        int(seq_len),
        qk_scale,
        int(block_table.shape[1]),
        PAGE_SIZE=k_cache.shape[1],
        GROUP_SIZE=group_size,
        HEAD_SPLITS=head_splits,
        SUB_GROUP_SIZE=sub_group_size,
        G=g_queries,
        BLOCK_M=block_m,
        BLOCK_B=block_b,
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        APPLY_GATE=gate is not None,
        num_warps=attn_num_warps,
        num_stages=1,
        **musa_opts,
    )
    return out


__all__ = ["qsa_sparse_paged_attention", "qsa_sparse_paged_prefill_union"]

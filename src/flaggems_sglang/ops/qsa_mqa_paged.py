# SPDX-License-Identifier: Apache-2.0
# Vendor-derived sections retain copyright of contributors to the vLLM project.
# Copyright 2026 FlagOS Contributors
"""qsa_mqa_paged; adapted from FlagGems-vllm PR #455 dependencies.

Source: flagos-ai/FlagGems-vllm@f775b37f3066e2935742d26c7592a5dd55499159.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


def _is_triton_device(*tensors: torch.Tensor) -> bool:
    """Return true for same-device accelerator tensors accepted by Triton."""

    return bool(
        tensors
        and len({tensor.device for tensor in tensors}) == 1
        and all(
            tensor.device.type not in ("cpu", "meta") for tensor in tensors
        )
    )


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    valid = (
        (row < num_rows)
        & (columns < num_columns)
        & (columns < visible)
        & (request >= 0)
        & (request < num_requests)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
    physical_page = tl.load(
        page_table_ptr
        + safe_request * stride_table_req
        + safe_logical_page * stride_table_page,
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_pages)
    safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr
            + row * stride_q_row
            + head * stride_q_head
            + dims * stride_q_dim,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        dot = tl.sum(keys * query[None, :], axis=1)
        score += tl.maximum(dot, 0.0)

    score /= score_divisor
    tl.store(
        logits_ptr + row * stride_logits_row + columns,
        tl.where(valid, score, -float("inf")),
        mask=(row < num_rows) & (columns < num_columns),
    )


@triton.jit
def _qsa_mqa_paged_dot_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    """Tensor-core/MFMA QSA score path expressed with portable ``tl.dot``."""

    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    heads = tl.arange(0, BLOCK_H)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    valid = (
        (row < num_rows)
        & (columns < num_columns)
        & (columns < visible)
        & (request >= 0)
        & (request < num_requests)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    physical_page = tl.load(
        page_table_ptr
        + safe_request * stride_table_req
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_pages)
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + heads[:, None] * stride_q_head
        + dims[None, :] * stride_q_dim,
        mask=(heads[:, None] < NUM_HEADS) & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * stride_cache_block
        + page_offset[None, :] * stride_cache_token
        + dims[:, None] * stride_cache_dim,
        mask=(dims[:, None] < HEAD_DIM) & valid[None, :],
        other=0.0,
    )
    dots = tl.dot(query, keys)
    score = tl.sum(tl.maximum(dots, 0.0), axis=0) / score_divisor
    tl.store(
        logits_ptr + row * stride_logits_row + columns,
        tl.where(valid, score, -float("inf")),
        mask=(row < num_rows) & (columns < num_columns),
    )


@triton.jit
def _qsa_mqa_paged_dot_persist_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MIN_SCORED_LEN: tl.constexpr,
    NUM_COL_CTAS: tl.constexpr,
) -> None:
    """Persistent-grid Tensor-core QSA score kernel with early exit for short/out-of-range tiles."""
    row = tl.program_id(0)
    col_pid = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if col_pid == 0:
        tl.store(visible_blocks_ptr + row, visible)
    col_start = col_pid * BLOCK_N
    max_col = tl.minimum(visible, num_columns)
    if (visible <= MIN_SCORED_LEN) | (col_start >= max_col):
        return
    dims = tl.arange(0, BLOCK_D)
    heads = tl.arange(0, BLOCK_H)
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + heads[:, None] * stride_q_head
        + dims[None, :] * stride_q_dim,
        mask=(heads[:, None] < NUM_HEADS) & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    row_ok = (row < num_rows) & (request >= 0) & (request < num_requests)
    pt_row_base = page_table_ptr + safe_request * stride_table_req
    logits_row_base = logits_ptr + row * stride_logits_row
    step = NUM_COL_CTAS * BLOCK_N
    while col_start < max_col:
        columns = col_start + tl.arange(0, BLOCK_N)
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        valid = (
            row_ok & (columns < max_col) & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            pt_row_base
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
            * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_pages)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys_nd = tl.load(
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        )
        dots = tl.dot(query, tl.trans(keys_nd))
        score = tl.sum(tl.maximum(dots, 0.0), axis=0) / score_divisor
        tl.store(
            logits_row_base + columns,
            tl.where(valid, score, -float("inf")),
            mask=(row < num_rows) & (columns < max_col),
        )
        col_start += step


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_columns",
        "num_pages",
        "num_requests",
        "stride_logits_row",
        "PAGE_TABLE_WIDTH",
    ]
)
def _qsa_mqa_paged_2d_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_TABLE_WIDTH,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MIN_SCORED_LEN: tl.constexpr,
) -> None:
    """2D Q-tiled FlashIndexer sharing each K tile across BLOCK_Q queries (64x less K bandwidth)."""
    q_pid = tl.program_id(0)
    k_pid = tl.program_id(1)
    q_start = q_pid * BLOCK_Q
    q_offs = q_start + tl.arange(0, BLOCK_Q)
    q_valid = q_offs < num_rows
    k_start = k_pid * BLOCK_N
    k_offs = k_start + tl.arange(0, BLOCK_N)
    d_offs = tl.arange(0, HEAD_DIM)

    req_ids = tl.load(token_to_req_ptr + q_offs, mask=q_valid, other=-1)
    safe_req = tl.minimum(tl.maximum(req_ids, 0), num_requests - 1)
    req_ok = q_valid & (req_ids >= 0) & (req_ids < num_requests)
    q_pos = tl.load(query_positions_ptr + q_offs, mask=q_valid, other=0)
    seq_lens = tl.load(sequence_lengths_ptr + safe_req, mask=req_ok, other=0)
    vis_q = tl.minimum(
        (q_pos + 1) // COMPRESS_RATIO, seq_lens // COMPRESS_RATIO
    )
    if k_pid == 0:
        tl.store(visible_blocks_ptr + q_offs, vis_q, mask=q_valid)

    max_vis = tl.max(tl.where(q_valid, vis_q, 0), axis=0)
    if (max_vis <= MIN_SCORED_LEN) | (k_start >= max_vis):
        return

    req_first = tl.min(tl.where(req_ok, req_ids, num_requests), axis=0)
    req_last = tl.max(tl.where(req_ok, req_ids, -1), axis=0)
    if PAGE_SIZE == 1:
        lp = k_offs
    else:
        lp = k_offs // PAGE_SIZE
        po = k_offs % PAGE_SIZE
    k_in_bounds = (
        (k_offs < num_columns) & (k_offs < max_vis) & (lp < PAGE_TABLE_WIDTH)
    )

    # Fast path: entire 64-query tile belongs to 1 request (99.9% of prefill tiles)
    if req_first == req_last:
        if (req_first < 0) | (req_first >= num_requests):
            return
        pp = tl.load(
            page_table_ptr
            + req_first * stride_table_req
            + tl.minimum(lp, PAGE_TABLE_WIDTH - 1) * stride_table_page,
            mask=k_in_bounds,
            other=-1,
        )
        k_valid = k_in_bounds & (pp >= 0) & (pp < num_pages)
        sp = tl.maximum(pp, 0).to(tl.int64)
        if PAGE_SIZE == 1:
            keys_nd = tl.load(
                k_cache_ptr
                + sp[:, None] * stride_cache_block
                + d_offs[None, :] * stride_cache_dim,
                mask=k_valid[:, None],
                other=0.0,
            )
        else:
            keys_nd = tl.load(
                k_cache_ptr
                + sp[:, None] * stride_cache_block
                + po[:, None] * stride_cache_token
                + d_offs[None, :] * stride_cache_dim,
                mask=k_valid[:, None],
                other=0.0,
            )
        keys_t = tl.trans(keys_nd)
        acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
        for h in tl.static_range(0, NUM_HEADS):
            qh = tl.load(
                q_ptr
                + q_offs[:, None] * stride_q_row
                + h * stride_q_head
                + d_offs[None, :] * stride_q_dim,
                mask=q_valid[:, None],
                other=0.0,
            )
            acc += tl.maximum(tl.dot(qh, keys_t), 0.0)
        acc /= score_divisor
        out_valid = (
            q_valid[:, None]
            & k_valid[None, :]
            & (k_offs[None, :] < vis_q[:, None])
        )
        tl.store(
            logits_ptr + q_offs[:, None] * stride_logits_row + k_offs[None, :],
            tl.where(out_valid, acc, -float("inf")),
            mask=q_valid[:, None] & (k_offs[None, :] < num_columns),
        )
        return

    # Boundary tile crossing a sequence boundary: iterate over distinct reqs in [req_first..req_last]
    acc_out = tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32)
    cur_req = req_first
    while cur_req <= req_last:
        if (cur_req >= 0) & (cur_req < num_requests):
            in_cur = req_ok & (req_ids == cur_req)
            if tl.max(in_cur.to(tl.int32), axis=0) > 0:
                pp = tl.load(
                    page_table_ptr
                    + cur_req * stride_table_req
                    + tl.minimum(lp, PAGE_TABLE_WIDTH - 1) * stride_table_page,
                    mask=k_in_bounds,
                    other=-1,
                )
                k_valid = k_in_bounds & (pp >= 0) & (pp < num_pages)
                sp = tl.maximum(pp, 0).to(tl.int64)
                if PAGE_SIZE == 1:
                    keys_nd = tl.load(
                        k_cache_ptr
                        + sp[:, None] * stride_cache_block
                        + d_offs[None, :] * stride_cache_dim,
                        mask=k_valid[:, None],
                        other=0.0,
                    )
                else:
                    keys_nd = tl.load(
                        k_cache_ptr
                        + sp[:, None] * stride_cache_block
                        + po[:, None] * stride_cache_token
                        + d_offs[None, :] * stride_cache_dim,
                        mask=k_valid[:, None],
                        other=0.0,
                    )
                keys_t = tl.trans(keys_nd)
                acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
                for h in tl.static_range(0, NUM_HEADS):
                    qh = tl.load(
                        q_ptr
                        + q_offs[:, None] * stride_q_row
                        + h * stride_q_head
                        + d_offs[None, :] * stride_q_dim,
                        mask=in_cur[:, None],
                        other=0.0,
                    )
                    acc += tl.maximum(tl.dot(qh, keys_t), 0.0)
                acc /= score_divisor
                ov = (
                    in_cur[:, None]
                    & k_valid[None, :]
                    & (k_offs[None, :] < vis_q[:, None])
                )
                acc_out = tl.where(ov, acc, acc_out)
        cur_req += 1
    tl.store(
        logits_ptr + q_offs[:, None] * stride_logits_row + k_offs[None, :],
        acc_out,
        mask=q_valid[:, None] & (k_offs[None, :] < num_columns),
    )


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def _use_qsa_mqa_dot(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Gate the portable dot path where it wins without hurting single-row decode."""

    return (
        q.shape[0] >= 8
        and q.shape[1:] == (4, 128)
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
    )


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    min_scored_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache."""

    _validate_mqa(q)
    if not _is_triton_device(q):
        raise NotImplementedError(
            "paged QSA scoring requires an accelerator Triton backend"
        )
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (
        not all(k_cache.shape[:2]) or not all(page_table.shape)
    ):
        raise ValueError(
            "QSA paged scoring cache and page table must be nonempty"
        )
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    score_divisor = (
        math.sqrt(q.shape[2]) if score_scale is None else score_scale
    )
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    logits = torch.empty(
        (q.shape[0], columns), dtype=torch.float32, device=q.device
    )
    visible_blocks = torch.empty(
        q.shape[0], dtype=torch.int32, device=q.device
    )
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    if (
        min_scored_len > 0
        and q.shape[1:] == (4, 128)
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
    ):
        # For large eager Prefill batches (many query rows sharing few sequences),
        # use the 2D Q-tiled FlashIndexer (64x less K cache bandwidth -> 13x faster).
        if q.shape[0] >= 64 and q.shape[0] >= page_table.shape[0] * 16:
            block_q, block_n = 64, 64
            _qsa_mqa_paged_2d_prefill_kernel[
                (
                    triton.cdiv(q.shape[0], block_q),
                    triton.cdiv(columns, block_n),
                )
            ](
                q,
                k_cache,
                page_table,
                token_to_req,
                query_positions,
                sequence_lengths,
                visible_blocks,
                logits,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(3),
                page_table.stride(0),
                page_table.stride(1),
                logits.stride(0),
                q.shape[0],
                columns,
                k_cache.shape[0],
                page_table.shape[0],
                float(score_divisor),
                int(page_table.shape[1]),
                PAGE_SIZE=k_cache.shape[1],
                NUM_HEADS=4,
                HEAD_DIM=128,
                BLOCK_Q=block_q,
                BLOCK_N=block_n,
                COMPRESS_RATIO=compress_ratio,
                MIN_SCORED_LEN=min_scored_len,
                num_warps=8,
                num_stages=2,
            )
            return logits, visible_blocks
        block_n = 64
        num_col_ctas = min(32, max(1, triton.cdiv(columns, block_n)))
        _qsa_mqa_paged_dot_persist_kernel[(q.shape[0], num_col_ctas)](
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(3),
            page_table.stride(0),
            page_table.stride(1),
            logits.stride(0),
            q.shape[0],
            columns,
            k_cache.shape[0],
            page_table.shape[0],
            float(score_divisor),
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_H=16,
            BLOCK_N=block_n,
            BLOCK_D=128,
            COMPRESS_RATIO=compress_ratio,
            MIN_SCORED_LEN=min_scored_len,
            NUM_COL_CTAS=num_col_ctas,
            num_warps=4,
            num_stages=2,
        )
        return logits, visible_blocks
    block_n = 32
    use_dot = _use_qsa_mqa_dot(q, k_cache)
    kernel = _qsa_mqa_paged_dot_kernel if use_dot else _qsa_mqa_paged_kernel
    dot_kwargs = {"BLOCK_H": 16, "num_stages": 2} if use_dot else {}
    kernel[(q.shape[0], triton.cdiv(columns, block_n))](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        num_warps=4,
        **dot_kwargs,
    )
    return logits, visible_blocks


__all__ = ["qsa_mqa_paged"]

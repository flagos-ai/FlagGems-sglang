# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Hygon DCU Triton kernel for update_kpool_write_plan_cuda_graph (v0 / v1 TLE)."""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

_VERSION = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(f"Unsupported GET_FLAGGEMS_VERSION: {_VERSION!r}")

tle = None
if _VERSION == "v1":
    try:
        from triton.experimental.tle import language as tle
    except ImportError as err:
        raise ImportError("v1 requires Triton TLE; use v0.") from err
    _tle_gpu = getattr(tle, "gpu", None)
    if not all(
        hasattr(_tle_gpu, name)
        for name in ("set_layout", "BlockEncoding", "SlicedEncoding")
    ):
        raise ImportError("v1 requires Triton TLE explicit-layout support.")

_WARP_SIZE = 64
_TLE_SUPPORT = {}

# Keep per-query output pointers eligible for 16B alignment specialization so
# TLE wide-vector stores (e.g. num_draft_tokens=4 -> dwordx4) lower cleanly.
_NO_SPEC_ALIGN = (
    "write_start_ptr",
    "req_indices_ptr",
    "page_table_ptr",
    "req_out_ptr",
    "start_out_ptr",
    "tail_start_out_ptr",
    "write_loc_out_ptr",
)


def _supports_tle(device_index: Optional[int]) -> bool:
    if device_index is None:
        return False
    if device_index not in _TLE_SUPPORT:
        props = torch.cuda.get_device_properties(device_index)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        _TLE_SUPPORT[device_index] = (
            triton.__version__.startswith("3.6.") and arch == "gfx936"
        )
    return _TLE_SUPPORT[device_index]


@triton.jit(
    do_not_specialize=(
        "batch_size",
        "table_stride",
        "table_cols",
        "loc_stride",
    ),
    do_not_specialize_on_alignment=_NO_SPEC_ALIGN,
)
def _update_kpool_write_plan_hygon_kernel(
    write_start_ptr,
    req_indices_ptr,
    page_table_ptr,
    req_out_ptr,
    start_out_ptr,
    tail_start_out_ptr,
    write_loc_out_ptr,
    pool_seq_out_ptr,
    seq_out_ptr,
    batch_size,
    table_stride,
    table_cols,
    loc_stride,
    POOL_SIZE: tl.constexpr,
    DRAFT_LEN: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_POOLS: tl.constexpr,
    HAS_PER_Q: tl.constexpr,
    BLOCK_BATCH: tl.constexpr,
    BLOCK_SPAN: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    """Single-wavefront vectorized KPool write-plan update (v0 / v1 TLE)."""
    program_id = tl.program_id(0)
    max_col = table_cols - 1
    IS_2D: tl.constexpr = USE_TLE and (BLOCK_SPAN > 1)
    LANES_BATCH: tl.constexpr = 64 if BLOCK_BATCH >= 64 else BLOCK_BATCH
    ELEMS_BATCH: tl.constexpr = BLOCK_BATCH // LANES_BATCH
    LANES_SPAN: tl.constexpr = 64 // LANES_BATCH
    ELEMS_SPAN: tl.constexpr = BLOCK_SPAN // LANES_SPAN

    if USE_TLE:
        batch_arange = tl.arange(0, BLOCK_BATCH)
        if BLOCK_SPAN == 1:
            layout: tl.constexpr = tle.gpu.BlockEncoding(
                (ELEMS_BATCH,), (LANES_BATCH,), (1,), (0,)
            )
            batch_local = tle.gpu.set_layout(batch_arange, layout)
            span_idx = 0
        else:
            layout: tl.constexpr = tle.gpu.BlockEncoding(
                (ELEMS_BATCH, ELEMS_SPAN),
                (LANES_BATCH, LANES_SPAN),
                (1, 1),
                (1, 0),
            )
            batch_local = tle.gpu.set_layout(
                batch_arange, tle.gpu.SlicedEncoding(1, layout)
            )
            span_idx = tle.gpu.set_layout(
                tl.arange(0, BLOCK_SPAN), tle.gpu.SlicedEncoding(0, layout)
            )
    else:
        flat_idx = tl.arange(0, BLOCK_BATCH * BLOCK_SPAN)
        batch_local = flat_idx if BLOCK_SPAN == 1 else flat_idx // BLOCK_SPAN
        span_idx = 0 if BLOCK_SPAN == 1 else flat_idx % BLOCK_SPAN
    batch_idx = program_id * BLOCK_BATCH + batch_local
    batch_mask = batch_idx < batch_size
    leader_mask = (
        batch_mask
        if (USE_TLE or BLOCK_SPAN == 1)
        else batch_mask & (span_idx == 0)
    )

    # Phase 1: load write_start and req_pool_indices concurrently.
    start_pos = tl.load(
        write_start_ptr + batch_idx, mask=batch_mask, other=0
    ).to(tl.int32)
    req_idx = tl.load(req_indices_ptr + batch_idx, mask=leader_mask, other=0)
    base_pool = start_pos // POOL_SIZE
    row_offset = (batch_idx.to(tl.int64) * DRAFT_LEN) * table_stride

    mask_tile = batch_mask[:, None] if IS_2D else batch_mask
    base_tile = base_pool[:, None] if IS_2D else base_pool
    row_tile = row_offset[:, None] if IS_2D else row_offset
    span_tile = span_idx[None, :] if IS_2D else span_idx

    # Phase 2: issue page-table gathers early to overlap with Phase 3 stores.
    SINGLE_TLE_POOL: tl.constexpr = USE_TLE and (MAX_POOLS == 1)
    if SINGLE_TLE_POOL or (MAX_POOLS <= BLOCK_SPAN):
        if SINGLE_TLE_POOL:
            pool_idx, pool_mask, gather_row = base_pool, batch_mask, row_offset
        else:
            pool_idx, gather_row = base_tile + span_tile, row_tile
            pool_mask = (
                mask_tile
                if MAX_POOLS == BLOCK_SPAN
                else mask_tile & (span_tile < MAX_POOLS)
            )
        page_group = pool_idx // PAGE_SIZE
        table_col = tl.minimum(tl.maximum(page_group * POOL_SIZE, 0), max_col)
        table_ptr = page_table_ptr + gather_row + table_col.to(tl.int64)
        page_entry = tl.load(table_ptr, mask=pool_mask, other=0).to(tl.int64)

    # Phase 3: write independent per-batch and per-query metadata outputs.
    tl.store(req_out_ptr + batch_idx, req_idx, mask=leader_mask)
    tl.store(start_out_ptr + batch_idx, start_pos, mask=leader_mask)
    tail_start = (base_pool * POOL_SIZE).to(tl.int32)
    tl.store(tail_start_out_ptr + batch_idx, tail_start, mask=leader_mask)
    if HAS_PER_Q:
        batch_tile = batch_idx[:, None] if IS_2D else batch_idx
        start_tile = start_pos[:, None] if IS_2D else start_pos
        for query_start in tl.static_range(0, DRAFT_LEN, BLOCK_SPAN):
            step = span_tile if query_start == 0 else query_start + span_tile
            query_mask = (
                mask_tile
                if DRAFT_LEN == BLOCK_SPAN
                else mask_tile & (step < DRAFT_LEN)
            )
            query_idx = batch_tile * DRAFT_LEN + step
            seqlen = start_tile + step + 1
            pool_seqlen = seqlen // POOL_SIZE
            tl.store(seq_out_ptr + query_idx, seqlen, mask=query_mask)
            tl.store(
                pool_seq_out_ptr + query_idx, pool_seqlen, mask=query_mask
            )

    # Phase 4: finalize and store coalesced write_loc_out.
    loc_offset = batch_idx.to(tl.int64) * loc_stride
    loc_tile = loc_offset[:, None] if IS_2D else loc_offset
    if SINGLE_TLE_POOL or (MAX_POOLS <= BLOCK_SPAN):
        loc_dst = loc_offset if SINGLE_TLE_POOL else loc_tile + span_tile
        pool_rem = pool_idx - page_group * PAGE_SIZE
        packed_page = page_entry // POOL_SIZE
        loc_val = (packed_page * PAGE_SIZE + pool_rem).to(tl.int64)
        tl.store(write_loc_out_ptr + loc_dst, loc_val, mask=pool_mask)
    else:
        for pool_start in tl.static_range(0, MAX_POOLS, BLOCK_SPAN):
            step = pool_start + span_tile
            loop_mask = mask_tile & (step < MAX_POOLS)
            loop_pool = base_tile + step
            loop_group = loop_pool // PAGE_SIZE
            col = tl.minimum(tl.maximum(loop_group * POOL_SIZE, 0), max_col)
            table_ptr = page_table_ptr + row_tile + col.to(tl.int64)
            entry = tl.load(table_ptr, mask=loop_mask, other=0).to(tl.int64)
            rem = loop_pool - loop_group * PAGE_SIZE
            loc = ((entry // POOL_SIZE) * PAGE_SIZE + rem).to(tl.int64)
            tl.store(write_loc_out_ptr + loc_tile + step, loc, mask=loop_mask)


def update_kpool_write_plan_cuda_graph(
    write_start: torch.Tensor,
    req_pool_indices: torch.Tensor,
    real_page_table: torch.Tensor,
    req_out: torch.Tensor,
    write_start_out: torch.Tensor,
    tail_logical_start_out: torch.Tensor,
    write_loc_out: torch.Tensor,
    pool_seqlens_per_q_out: Optional[torch.Tensor],
    seqlens_per_q_out: Optional[torch.Tensor],
    *,
    kpool: int,
    num_draft_tokens: int,
    index_page_size: int,
) -> None:
    batch_size = write_start.shape[0]
    if batch_size == 0:
        return
    max_closed_pools = (num_draft_tokens + kpool - 1) // kpool
    assert write_loc_out.shape == (batch_size, max_closed_pools)
    assert write_loc_out.stride(1) == 1
    has_per_q = pool_seqlens_per_q_out is not None
    assert has_per_q == (seqlens_per_q_out is not None)

    active_span = num_draft_tokens if has_per_q else max_closed_pools
    use_tle = (
        _VERSION == "v1"
        and active_span <= (_WARP_SIZE // 2)
        and _supports_tle(write_start.device.index)
    )
    span_pow2 = 1 << (active_span - 1).bit_length()
    block_span = min(_WARP_SIZE, span_pow2) if active_span > 1 else 1
    wide_per_q = has_per_q and use_tle and max_closed_pools == 1
    if wide_per_q and block_span == num_draft_tokens and block_span in (2, 4):
        block_batch = _WARP_SIZE
    elif not has_per_q and max_closed_pools == 1 and batch_size > _WARP_SIZE:
        block_batch = 128
    else:
        block_batch = _WARP_SIZE // block_span
    num_programs = (batch_size + block_batch - 1) // block_batch

    pool_seqlens_arg = pool_seqlens_per_q_out if has_per_q else write_start
    seqlens_arg = seqlens_per_q_out if has_per_q else write_start
    _update_kpool_write_plan_hygon_kernel[(num_programs,)](
        write_start,
        req_pool_indices,
        real_page_table,
        req_out,
        write_start_out,
        tail_logical_start_out,
        write_loc_out,
        pool_seqlens_arg,
        seqlens_arg,
        batch_size,
        real_page_table.stride(0),
        real_page_table.shape[1],
        write_loc_out.stride(0),
        POOL_SIZE=kpool,
        DRAFT_LEN=num_draft_tokens,
        PAGE_SIZE=index_page_size,
        MAX_POOLS=max_closed_pools,
        HAS_PER_Q=has_per_q,
        BLOCK_BATCH=block_batch,
        BLOCK_SPAN=block_span,
        USE_TLE=use_tle,
        num_warps=1,
    )


__all__ = ["update_kpool_write_plan_cuda_graph"]

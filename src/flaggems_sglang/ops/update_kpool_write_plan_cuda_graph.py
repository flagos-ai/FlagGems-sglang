# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verbatim SGLang KPool write-plan update (no kernel/launch changes).

Source: sgl-project/sglang@f534dbaeb2d07c67951d905c628d2888e1ca1673
python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py
Only imports, this module docstring and __all__ are local integration.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


def kpool_max_closed_pools(num_draft_tokens: int, kpool: int) -> int:
    return (num_draft_tokens + kpool - 1) // kpool


def _prep_update_kpool_write_plan_launch(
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
):
    # Eager and captured replay must share one launch spec, including
    # N > kpool where one write closes multiple pools.
    max_closed_pools = kpool_max_closed_pools(num_draft_tokens, kpool)
    bs = write_start.shape[0]

    assert write_loc_out.shape == (bs, max_closed_pools), write_loc_out.shape
    assert write_loc_out.stride(1) == 1, write_loc_out.stride()

    has_per_q_outputs = pool_seqlens_per_q_out is not None
    assert has_per_q_outputs == (
        seqlens_per_q_out is not None
    ), "pool_seqlens_per_q_out and seqlens_per_q_out must be both set or both None"
    per_q_dummy = (
        pool_seqlens_per_q_out
        if has_per_q_outputs
        else torch.empty(1, dtype=torch.int32, device=write_start.device)
    )

    args = (
        write_start,
        req_pool_indices,
        real_page_table,
        req_out,
        write_start_out,
        tail_logical_start_out,
        write_loc_out,
        pool_seqlens_per_q_out if has_per_q_outputs else per_q_dummy,
        seqlens_per_q_out if has_per_q_outputs else per_q_dummy,
        real_page_table.stride(0),
        real_page_table.shape[1],
        write_loc_out.stride(0),
    )
    constexprs = dict(
        POOL_SIZE=kpool,
        N=num_draft_tokens,
        INDEX_PAGE_SIZE=index_page_size,
        MAX_CLOSED_POOLS=max_closed_pools,
        HAS_PER_Q=has_per_q_outputs,
    )
    return bs, args, constexprs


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
    if write_start.shape[0] == 0:
        return
    bs, args, constexprs = _prep_update_kpool_write_plan_launch(
        write_start,
        req_pool_indices,
        real_page_table,
        req_out,
        write_start_out,
        tail_logical_start_out,
        write_loc_out,
        pool_seqlens_per_q_out,
        seqlens_per_q_out,
        kpool=kpool,
        num_draft_tokens=num_draft_tokens,
        index_page_size=index_page_size,
    )
    _update_kpool_write_plan_kernel[(bs,)](*args, **constexprs)


@triton.jit
def _update_kpool_write_plan_kernel(
    write_start_ptr,
    req_pool_indices_ptr,
    real_page_table_ptr,
    req_out_ptr,
    write_start_out_ptr,
    tail_logical_start_out_ptr,
    write_loc_out_ptr,
    pool_seqlens_per_q_out_ptr,
    seqlens_per_q_out_ptr,
    real_page_table_stride_0,
    real_page_table_cols,
    write_loc_out_stride_0,
    POOL_SIZE: tl.constexpr,
    N: tl.constexpr,
    INDEX_PAGE_SIZE: tl.constexpr,
    MAX_CLOSED_POOLS: tl.constexpr,
    HAS_PER_Q: tl.constexpr,
):
    b = tl.program_id(0)
    ws = tl.load(write_start_ptr + b).to(tl.int32)
    req = tl.load(req_pool_indices_ptr + b)
    base_pool = ws // POOL_SIZE

    if HAS_PER_Q:
        for k in tl.static_range(0, N):
            row = b * N + k
            seqlen_per_q = ws + k + 1
            tl.store(seqlens_per_q_out_ptr + row, seqlen_per_q)
            tl.store(
                pool_seqlens_per_q_out_ptr + row, seqlen_per_q // POOL_SIZE
            )

    tl.store(req_out_ptr + b, req)
    tl.store(write_start_out_ptr + b, ws)
    tl.store(
        tail_logical_start_out_ptr + b, (base_pool * POOL_SIZE).to(tl.int32)
    )
    for p in tl.static_range(0, MAX_CLOSED_POOLS):
        pool_id = base_pool + p
        pool_page_group = pool_id // INDEX_PAGE_SIZE
        token_page_row = pool_page_group * POOL_SIZE
        token_page_row = tl.minimum(
            tl.maximum(token_page_row, 0), real_page_table_cols - 1
        )
        # Promote the row term before multiplication; 1M-context strides
        # overflow int32 around row 2048.
        packed_page = (
            tl.load(
                real_page_table_ptr
                + (b * N).to(tl.int64) * real_page_table_stride_0
                + token_page_row
            ).to(tl.int64)
            // POOL_SIZE
        )
        write_loc = packed_page * INDEX_PAGE_SIZE + (pool_id % INDEX_PAGE_SIZE)
        tl.store(
            write_loc_out_ptr + b * write_loc_out_stride_0 + p,
            write_loc.to(tl.int64),
        )


__all__ = ["update_kpool_write_plan_cuda_graph"]

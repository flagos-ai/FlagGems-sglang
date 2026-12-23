# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend KPool write-plan update (GET_FLAGGEMS_VERSION: v0 Triton, v1 TLE)."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

_IMPLEMENTATION_VERSION = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _IMPLEMENTATION_VERSION not in ("v0", "v1"):
    raise ValueError(f"Bad GET_FLAGGEMS_VERSION: {_IMPLEMENTATION_VERSION!r}")


@lru_cache(maxsize=8)
def _is_ascend_910b(device_index: int) -> bool:
    return torch.npu.get_device_name(device_index).startswith("Ascend910B")


@lru_cache(maxsize=None)
def _vector_core_count(device_index: int) -> int:
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(
            device_index
        )
    except (AttributeError, RuntimeError):
        return 40
    return props.get("num_vectorcore") or 40


if _IMPLEMENTATION_VERSION == "v1":
    try:
        import triton.experimental.tle.language as tle
        from triton.experimental.tle.language import dsa
    except ImportError as error:
        raise ImportError("v1 requires Triton TLE with Ascend DSA") from error
    try:
        from triton.experimental.tle.language import raw
        from triton.experimental.tle.raw import dialect

        _src = Path(__file__).with_suffix(".cpp")
        _pipe = {"core": "vector", "pipe": "PIPE_V"}
        _reg = lambda fn: dialect(
            name="cann", file=_src, extern_func_name=fn, pipeline=_pipe
        )(lambda *args, **kwargs: None)
        _decode_pack = _reg("kpool_decode_pack")
        _verify_pack = _reg("kpool_verify_pack")
    except (ImportError, ValueError):
        raw = _decode_pack = _verify_pack = None
else:
    tle = dsa = raw = _decode_pack = _verify_pack = None


@triton.jit
def _div_pow2(val, div: tl.constexpr):
    return val >> 2 if div == 4 else (val >> 4 if div == 16 else val // div)


@triton.jit
def _load_async(ptr, mask, EXACT: tl.constexpr):
    if EXACT:
        return tle.load(ptr, is_async=True)
    return tle.load(ptr, mask=mask, other=0, is_async=True)


@triton.jit
def _store_opt(ptr, values, mask, UNMASKED: tl.constexpr):
    if UNMASKED:
        tl.store(ptr, values)
    else:
        tl.store(ptr, values, mask=mask)


@triton.jit
def _kpool_write_plan_kernel(
    start_ptr,
    req_in_ptr,
    table_ref,
    req_out_ptr,
    start_out_ptr,
    tail_out_ptr,
    loc_out_ptr,
    pseq_out_ptr,
    seq_out_ptr,
    batch_size,
    row_stride,
    max_col,
    loc_stride_0,
    POOL_SIZE: tl.constexpr,
    N_DRAFT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_POOLS: tl.constexpr,
    HAS_PER_Q: tl.constexpr,
    BLK_ROWS: tl.constexpr,
    EXACT_B: tl.constexpr,
    Q_ALLOC: tl.constexpr,
    LOC_ALLOC: tl.constexpr,
):
    if BLK_ROWS > 1:
        block_start = tl.program_id(0) * BLK_ROWS
        rows = block_start + tl.arange(0, BLK_ROWS)
        mask = rows < batch_size
        rem = batch_size - block_start
        valid_rows = BLK_ROWS if EXACT_B else tl.minimum(BLK_ROWS, rem)
        starts = _load_async(start_ptr + rows, mask, EXACT_B).to(tl.int32)
        reqs = _load_async(req_in_ptr + rows, mask, EXACT_B)
        _store_opt(req_out_ptr + rows, reqs, mask, EXACT_B)
        _store_opt(start_out_ptr + rows, starts, mask, EXACT_B)

        stride = row_stride.to(tl.int64)
        addr = table_ref.to(tl.int64) + block_start.to(tl.int64) * stride * 4
        col_lo = max_col.to(tl.int64) & 0xFFFFFFFF
        shape = col_lo | (valid_rows.to(tl.int64) << 32)
        meta: tl.constexpr = N_POOLS | (N_DRAFT << 16) if HAS_PER_Q else 1
        param_idx = tl.arange(0, 4)
        params = tl.full([4], meta, tl.int64)
        params = tl.where(param_idx == 0, addr, params)
        params = tl.where(param_idx == 1, stride, params)
        params = tl.where(param_idx == 2, shape, params)

        tail = dsa.to_tensor(dsa.alloc([BLK_ROWS], tl.int32, dsa.ascend.UB))
        locs = dsa.to_tensor(dsa.alloc([LOC_ALLOC], tl.int64, dsa.ascend.UB))
        if not HAS_PER_Q:
            args = [starts, params, tail, locs]
            tail, locs = raw.call(_decode_pack, args, output_indices=[2, 3])
            _store_opt(loc_out_ptr + rows, locs, mask, EXACT_B)
        else:
            seqs = dsa.to_tensor(dsa.alloc([Q_ALLOC], tl.int32, dsa.ascend.UB))
            pseq = dsa.to_tensor(dsa.alloc([Q_ALLOC], tl.int32, dsa.ascend.UB))
            args = [starts, params, tail, locs, seqs, pseq]
            tail, locs, seqs, pseq = raw.call(
                _verify_pack, args, output_indices=[2, 3, 4, 5]
            )
            q_offs = tl.arange(0, Q_ALLOC)
            q_base = block_start * N_DRAFT + q_offs
            q_mask = q_offs < valid_rows * N_DRAFT
            exact_q: tl.constexpr = EXACT_B and Q_ALLOC == BLK_ROWS * N_DRAFT
            _store_opt(seq_out_ptr + q_base, seqs, q_mask, exact_q)
            _store_opt(pseq_out_ptr + q_base, pseq, q_mask, exact_q)
            l_offs = tl.arange(0, LOC_ALLOC)
            l_base = block_start * N_POOLS + l_offs
            l_mask = l_offs < valid_rows * N_POOLS
            exact_l: tl.constexpr = EXACT_B and LOC_ALLOC == BLK_ROWS * N_POOLS
            _store_opt(loc_out_ptr + l_base, locs, l_mask, exact_l)
        _store_opt(tail_out_ptr + rows, tail, mask, EXACT_B)
    else:
        row = tl.program_id(0)
        start = tl.load(start_ptr + row).to(tl.int32)
        base_pool = _div_pow2(start, POOL_SIZE)
        tl.store(req_out_ptr + row, tl.load(req_in_ptr + row))
        tl.store(start_out_ptr + row, start)
        tl.store(tail_out_ptr + row, (base_pool * POOL_SIZE).to(tl.int32))
        if HAS_PER_Q:
            drafts = tl.arange(0, Q_ALLOC)
            seqlens = start + (drafts + 1)
            pool_seqs = _div_pow2(seqlens, POOL_SIZE)
            q_offs = row * N_DRAFT + drafts
            d_mask = drafts < N_DRAFT
            exact_d: tl.constexpr = N_DRAFT == Q_ALLOC
            _store_opt(seq_out_ptr + q_offs, seqlens, d_mask, exact_d)
            _store_opt(pseq_out_ptr + q_offs, pool_seqs, d_mask, exact_d)

        row_table = table_ref + row.to(tl.int64) * row_stride.to(tl.int64)
        out_row = loc_out_ptr + row * loc_stride_0
        if N_POOLS == 1:
            page = _div_pow2(base_pool, PAGE_SIZE)
            col = tl.minimum(tl.maximum(page * POOL_SIZE, 0), max_col)
            phys = _div_pow2(tl.load(row_table + col).to(tl.int32), POOL_SIZE)
            rem = (base_pool - page * PAGE_SIZE).to(tl.int64)
            tl.store(out_row, phys.to(tl.int64) * PAGE_SIZE + rem)
        else:
            pools = tl.arange(0, LOC_ALLOC)
            pool_mask = pools < N_POOLS
            pool_ids = base_pool + pools
            page_ids = _div_pow2(pool_ids, PAGE_SIZE)
            page_rem = pool_ids - page_ids * PAGE_SIZE
            if N_POOLS <= PAGE_SIZE:
                page0 = _div_pow2(base_pool, PAGE_SIZE)
                col0 = tl.minimum(tl.maximum(page0 * POOL_SIZE, 0), max_col)
                raw0 = tl.load(row_table + col0).to(tl.int32)
                phys0 = _div_pow2(raw0, POOL_SIZE)
                page1 = _div_pow2(base_pool + N_POOLS - 1, PAGE_SIZE)
                phys1 = phys0
                if page1 != page0:
                    col = tl.minimum(tl.maximum(page1 * POOL_SIZE, 0), max_col)
                    raw1 = tl.load(row_table + col).to(tl.int32)
                    phys1 = _div_pow2(raw1, POOL_SIZE)
                phys = tl.where(page_ids == page0, phys0, phys1)
            else:
                cols = tl.minimum(tl.maximum(page_ids * POOL_SIZE, 0), max_col)
                raw_vals = tl.load(row_table + cols, mask=pool_mask, other=0)
                phys = _div_pow2(raw_vals.to(tl.int32), POOL_SIZE)
            locs = phys.to(tl.int64) * PAGE_SIZE + page_rem.to(tl.int64)
            exact_p: tl.constexpr = N_POOLS == LOC_ALLOC
            _store_opt(out_row + pools, locs, pool_mask, exact_p)


@triton.jit
def _kpool_write_plan_strided_kernel(
    start_ptr,
    req_in_ptr,
    table_ref,
    req_out_ptr,
    start_out_ptr,
    tail_out_ptr,
    loc_out_ptr,
    pseq_out_ptr,
    seq_out_ptr,
    batch_size,
    row_stride,
    max_col,
    loc_stride_0,
    POOL_SIZE: tl.constexpr,
    N_DRAFT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_POOLS: tl.constexpr,
    HAS_PER_Q: tl.constexpr,
    BLK_ROWS: tl.constexpr,
    EXACT_B: tl.constexpr,
    Q_ALLOC: tl.constexpr,
    LOC_ALLOC: tl.constexpr,
):
    if BLK_ROWS > 1:
        step = tl.num_programs(0) * BLK_ROWS
        for block_start in range(
            tl.program_id(0) * BLK_ROWS, batch_size, step
        ):
            rows = block_start + tl.arange(0, BLK_ROWS)
            mask = rows < batch_size
            rem = batch_size - block_start
            valid_rows = BLK_ROWS if EXACT_B else tl.minimum(BLK_ROWS, rem)
            starts = _load_async(start_ptr + rows, mask, EXACT_B).to(tl.int32)
            reqs = _load_async(req_in_ptr + rows, mask, EXACT_B)
            _store_opt(req_out_ptr + rows, reqs, mask, EXACT_B)
            _store_opt(start_out_ptr + rows, starts, mask, EXACT_B)

            stride = row_stride.to(tl.int64)
            addr = (
                table_ref.to(tl.int64) + block_start.to(tl.int64) * stride * 4
            )
            col_lo = max_col.to(tl.int64) & 0xFFFFFFFF
            shape = col_lo | (valid_rows.to(tl.int64) << 32)
            meta: tl.constexpr = N_POOLS | (N_DRAFT << 16) if HAS_PER_Q else 1
            param_idx = tl.arange(0, 4)
            params = tl.full([4], meta, tl.int64)
            params = tl.where(param_idx == 0, addr, params)
            params = tl.where(param_idx == 1, stride, params)
            params = tl.where(param_idx == 2, shape, params)

            tail = dsa.to_tensor(
                dsa.alloc([BLK_ROWS], tl.int32, dsa.ascend.UB)
            )
            locs = dsa.to_tensor(
                dsa.alloc([LOC_ALLOC], tl.int64, dsa.ascend.UB)
            )
            if not HAS_PER_Q:
                args = [starts, params, tail, locs]
                tail, locs = raw.call(
                    _decode_pack, args, output_indices=[2, 3]
                )
                _store_opt(loc_out_ptr + rows, locs, mask, EXACT_B)
            else:
                seqs = dsa.to_tensor(
                    dsa.alloc([Q_ALLOC], tl.int32, dsa.ascend.UB)
                )
                pseq = dsa.to_tensor(
                    dsa.alloc([Q_ALLOC], tl.int32, dsa.ascend.UB)
                )
                args = [starts, params, tail, locs, seqs, pseq]
                tail, locs, seqs, pseq = raw.call(
                    _verify_pack, args, output_indices=[2, 3, 4, 5]
                )
                q_offs = tl.arange(0, Q_ALLOC)
                q_base = block_start * N_DRAFT + q_offs
                q_mask = q_offs < valid_rows * N_DRAFT
                exact_q: tl.constexpr = (
                    EXACT_B and Q_ALLOC == BLK_ROWS * N_DRAFT
                )
                _store_opt(seq_out_ptr + q_base, seqs, q_mask, exact_q)
                _store_opt(pseq_out_ptr + q_base, pseq, q_mask, exact_q)
                l_offs = tl.arange(0, LOC_ALLOC)
                l_base = block_start * N_POOLS + l_offs
                l_mask = l_offs < valid_rows * N_POOLS
                exact_l: tl.constexpr = (
                    EXACT_B and LOC_ALLOC == BLK_ROWS * N_POOLS
                )
                _store_opt(loc_out_ptr + l_base, locs, l_mask, exact_l)
            _store_opt(tail_out_ptr + rows, tail, mask, EXACT_B)
    else:
        for row in range(tl.program_id(0), batch_size, tl.num_programs(0)):
            start = tl.load(start_ptr + row).to(tl.int32)
            base_pool = _div_pow2(start, POOL_SIZE)
            tl.store(req_out_ptr + row, tl.load(req_in_ptr + row))
            tl.store(start_out_ptr + row, start)
            tl.store(tail_out_ptr + row, (base_pool * POOL_SIZE).to(tl.int32))
            if HAS_PER_Q:
                drafts = tl.arange(0, Q_ALLOC)
                seqlens = start + (drafts + 1)
                pool_seqs = _div_pow2(seqlens, POOL_SIZE)
                q_offs = row * N_DRAFT + drafts
                d_mask = drafts < N_DRAFT
                exact_d: tl.constexpr = N_DRAFT == Q_ALLOC
                _store_opt(seq_out_ptr + q_offs, seqlens, d_mask, exact_d)
                _store_opt(pseq_out_ptr + q_offs, pool_seqs, d_mask, exact_d)

            row_table = table_ref + row.to(tl.int64) * row_stride.to(tl.int64)
            out_row = loc_out_ptr + row * loc_stride_0
            if N_POOLS == 1:
                page = _div_pow2(base_pool, PAGE_SIZE)
                col = tl.minimum(tl.maximum(page * POOL_SIZE, 0), max_col)
                phys = _div_pow2(
                    tl.load(row_table + col).to(tl.int32), POOL_SIZE
                )
                rem = (base_pool - page * PAGE_SIZE).to(tl.int64)
                tl.store(out_row, phys.to(tl.int64) * PAGE_SIZE + rem)
            else:
                pools = tl.arange(0, LOC_ALLOC)
                pool_mask = pools < N_POOLS
                pool_ids = base_pool + pools
                page_ids = _div_pow2(pool_ids, PAGE_SIZE)
                page_rem = pool_ids - page_ids * PAGE_SIZE
                if N_POOLS <= PAGE_SIZE:
                    page0 = _div_pow2(base_pool, PAGE_SIZE)
                    col0 = tl.minimum(
                        tl.maximum(page0 * POOL_SIZE, 0), max_col
                    )
                    raw0 = tl.load(row_table + col0).to(tl.int32)
                    phys0 = _div_pow2(raw0, POOL_SIZE)
                    page1 = _div_pow2(base_pool + N_POOLS - 1, PAGE_SIZE)
                    phys1 = phys0
                    if page1 != page0:
                        col = tl.minimum(
                            tl.maximum(page1 * POOL_SIZE, 0), max_col
                        )
                        raw1 = tl.load(row_table + col).to(tl.int32)
                        phys1 = _div_pow2(raw1, POOL_SIZE)
                    phys = tl.where(page_ids == page0, phys0, phys1)
                else:
                    cols = tl.minimum(
                        tl.maximum(page_ids * POOL_SIZE, 0), max_col
                    )
                    raw_vals = tl.load(
                        row_table + cols, mask=pool_mask, other=0
                    )
                    phys = _div_pow2(raw_vals.to(tl.int32), POOL_SIZE)
                locs = phys.to(tl.int64) * PAGE_SIZE + page_rem.to(tl.int64)
                exact_p: tl.constexpr = N_POOLS == LOC_ALLOC
                _store_opt(out_row + pools, locs, pool_mask, exact_p)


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
    """Build the KPool write plan in place on Ascend NPU."""
    batch_size = write_start.shape[0]
    if batch_size == 0:
        return
    max_pools = (num_draft_tokens + kpool - 1) // kpool
    assert write_loc_out.shape == (batch_size, max_pools)
    assert write_loc_out.stride(1) == 1
    has_per_q = pool_seqlens_per_q_out is not None
    assert has_per_q == (seqlens_per_q_out is not None)
    tbl = real_page_table
    device_index = write_start.device.index or 0
    use_tle = (
        _IMPLEMENTATION_VERSION == "v1"
        and _decode_pack is not None
        and (kpool, index_page_size) == (4, 16)
        and max_pools <= 16
        and num_draft_tokens <= 1024
        and write_loc_out.stride(0) == max_pools
        and tbl.dtype == torch.int32
        and tbl.stride(1) == 1
        and tbl.device.type == write_start.device.type == "npu"
        and batch_size >= (5 if has_per_q else 8)
        and _is_ascend_910b(device_index)
    )
    if not use_tle:
        block_rows = 1
    elif not has_per_q:
        tier = (batch_size > 16) + (batch_size > 32) + (batch_size > 128)
        block_rows = (4, 8, 16, 32)[tier]
    elif batch_size < 16 or (batch_size <= 24 and max_pools > 1):
        block_rows = 2
    else:
        block_rows = 8 if (batch_size > 32 and max_pools == 1) else 4
    pow2 = triton.next_power_of_2
    query_alloc = pow2(block_rows * num_draft_tokens) if has_per_q else 1
    loc_count = block_rows * max_pools
    loc_alloc = block_rows if (use_tle and not has_per_q) else pow2(loc_count)
    num_blocks = triton.cdiv(batch_size, block_rows)
    cores = _vector_core_count(device_index)
    if num_blocks <= cores:
        kernel = _kpool_write_plan_kernel
        grid = (num_blocks,)
    else:
        kernel = _kpool_write_plan_strided_kernel
        grid = (cores,)
    kernel[grid](
        write_start,
        req_pool_indices,
        tbl.data_ptr() if use_tle else tbl,
        req_out,
        write_start_out,
        tail_logical_start_out,
        write_loc_out,
        pool_seqlens_per_q_out if has_per_q else write_start_out,
        seqlens_per_q_out if has_per_q else write_start_out,
        batch_size,
        num_draft_tokens * tbl.stride(0),
        tbl.shape[1] - 1,
        write_loc_out.stride(0),
        POOL_SIZE=kpool,
        N_DRAFT=num_draft_tokens,
        PAGE_SIZE=index_page_size,
        N_POOLS=max_pools,
        HAS_PER_Q=has_per_q,
        BLK_ROWS=block_rows,
        EXACT_B=(batch_size % block_rows == 0),
        Q_ALLOC=query_alloc,
        LOC_ALLOC=loc_alloc,
    )


__all__ = ["update_kpool_write_plan_cuda_graph"]

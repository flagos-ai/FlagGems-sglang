# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )

_WAVE_SIZE = 64


if _VERSION == "v0":

    @triton.jit
    def _store_metadata(r, w, t, base, lane, req, ws, tail, mask):
        tl.store(r + base + lane, req, mask)
        tl.store(w + base + lane, ws, mask)
        tl.store(t + base + lane, tail, mask)

    @triton.jit(
        do_not_specialize=range(24),
        do_not_specialize_on_alignment=range(24),
    )
    def _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v0(
        starts,
        requests,
        pages,
        r0,
        w0,
        t0,
        l0,
        r1,
        w1,
        t1,
        l1,
        r2,
        w2,
        t2,
        l2,
        r3,
        w3,
        t3,
        l3,
        row_stride: tl.int64,
        bs: tl.int32,
        pool: tl.int32,
        slots: tl.int32,
        fourth: tl.int32,
    ):
        pid = tl.program_id(0)
        lane = tl.arange(0, 64)
        row = pid * 64 + lane
        valid = row < bs
        src = tl.minimum(row, bs - 1).to(tl.int64)
        ws = tl.load(starts + src).to(tl.int32)
        req = tl.load(requests + src)

        # Compute page and block in parallel. Truncating twice by positive
        # integers is equivalent to truncating once by their product.
        span = pool.to(tl.int64) * slots
        # Any divisor above abs(INT_MIN) gives a zero quotient.
        denom = tl.minimum(span, (1 << 31) + 1).to(tl.uint32)
        magnitude = tl.abs(ws.to(tl.int64)).to(tl.uint32)
        group_abs = (magnitude // denom).to(tl.int64)
        group = tl.where(ws < 0, -group_abs, group_abs).to(tl.int32)
        block = ws // pool
        tail = block * pool
        within = block - group * slots

        page = tl.load(pages + src * row_stride + group.to(tl.int64))

        # Issue the independent stores while waiting for the page lookup.
        base = pid.to(tl.int64) * 64
        _store_metadata(r0, w0, t0, base, lane, req, ws, tail, valid)
        _store_metadata(r1, w1, t1, base, lane, req, ws, tail, valid)
        _store_metadata(r2, w2, t2, base, lane, req, ws, tail, valid)
        loc = page.to(tl.int64) * slots + within
        tl.store(l0 + base + lane, loc, valid)
        tl.store(l1 + base + lane, loc, valid)
        tl.store(l2 + base + lane, loc, valid)
        if fourth:
            _store_metadata(r3, w3, t3, base, lane, req, ws, tail, valid)
            tl.store(l3 + base + lane, loc, valid)

    _kernel = _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v0

elif _VERSION == "v1":
    from triton.experimental.tle.language import raw as tle_raw
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="hcu",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="KPoolDecode",
    )
    def _decode(*args): ...

    @triton.jit(
        do_not_specialize=range(24),
        do_not_specialize_on_alignment=range(24),
    )
    def _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v1(
        starts,
        requests,
        pages,
        r0,
        w0,
        t0,
        l0,
        r1,
        w1,
        t1,
        l1,
        r2,
        w2,
        t2,
        l2,
        r3,
        w3,
        t3,
        l3,
        row_stride: tl.int64,
        bs: tl.int32,
        pool: tl.int32,
        slots: tl.int32,
        fourth: tl.int32,
    ):
        # Derive widths from pointer types. They fold away during inlining.
        ptrs = (
            starts,
            requests,
            pages,
            r0,
            w0,
            t0,
            l0,
            r1,
            w1,
            t1,
            l1,
            r2,
            w2,
            t2,
            l2,
            r3,
            w3,
            t3,
            l3,
        )
        args = ()
        for i in tl.static_range(19):
            p = ptrs[i]
            ty = p.dtype.element_ty
            tl.static_assert((ty == tl.int32) | (ty == tl.int64))
            size = 8 if ty == tl.int64 else 4
            args += (p, tl.full((), size, tl.int32))
        tle_raw.call(_decode, args + (row_stride, bs, pool, slots, fourth))

    _kernel = _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v1


def update_kpool_write_plan_cuda_graph_multi_decode(
    write_start: torch.Tensor,
    req_pool_indices: torch.Tensor,
    real_page_table: torch.Tensor,
    req_out0: torch.Tensor,
    write_start_out0: torch.Tensor,
    tail_logical_start_out0: torch.Tensor,
    write_loc_out0: torch.Tensor,
    req_out1: torch.Tensor,
    write_start_out1: torch.Tensor,
    tail_logical_start_out1: torch.Tensor,
    write_loc_out1: torch.Tensor,
    req_out2: torch.Tensor,
    write_start_out2: torch.Tensor,
    tail_logical_start_out2: torch.Tensor,
    write_loc_out2: torch.Tensor,
    req_out3: Optional[torch.Tensor] = None,
    write_start_out3: Optional[torch.Tensor] = None,
    tail_logical_start_out3: Optional[torch.Tensor] = None,
    write_loc_out3: Optional[torch.Tensor] = None,
    *,
    pool_size: int,
    slots_per_page: int,
) -> None:
    bs = write_start.shape[0]
    if bs == 0:
        return
    has_fourth = req_out3 is not None
    assert has_fourth == (
        write_start_out3 is not None
        and tail_logical_start_out3 is not None
        and write_loc_out3 is not None
    ), "fourth decode plan outputs must be all set or all None"

    grid = (triton.cdiv(bs, _WAVE_SIZE),)
    _kernel[grid](
        write_start,
        req_pool_indices,
        real_page_table,
        req_out0,
        write_start_out0,
        tail_logical_start_out0,
        write_loc_out0,
        req_out1,
        write_start_out1,
        tail_logical_start_out1,
        write_loc_out1,
        req_out2,
        write_start_out2,
        tail_logical_start_out2,
        write_loc_out2,
        req_out3 if has_fourth else req_out2,
        write_start_out3 if has_fourth else write_start_out2,
        tail_logical_start_out3 if has_fourth else tail_logical_start_out2,
        write_loc_out3 if has_fourth else write_loc_out2,
        real_page_table.stride(0),
        bs,
        pool_size,
        slots_per_page,
        int(has_fourth),
        num_warps=1,
    )


__all__ = ["update_kpool_write_plan_cuda_graph_multi_decode"]

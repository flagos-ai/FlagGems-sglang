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

"""Ascend KPool decode write plans with Triton v0 and TLE v1."""

import os
from functools import cache
from typing import Optional

import torch
import triton
import triton.language as tl

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )

_MAX_GRID = 65535
_BURST_ROWS = 8  # One 32-byte transfer of int32 starts.
_CACHE_LINE_ROWS = 16  # One 64-byte line of int32 starts.
_RUNTIME_ARGS = range(24)  # 19 tensor pointers and five runtime scalars.


@triton.jit
def _page_index(block, slots):
    col = (block.to(tl.int64) // slots).to(block.dtype)
    return col.to(tl.int64), block - col * slots


@triton.jit
def _row_range(bs):
    # A capped grid may assign several rows to the same program.
    pid = tl.program_id(0).to(tl.int64)
    return pid, bs.to(tl.int64), tl.num_programs(0).to(tl.int64)


@triton.jit
def _read_row(starts, requests, pages, row, row_stride, pool, slots):
    ws = tl.load(starts + row).to(tl.int32)
    req = tl.load(requests + row)
    block = ws.to(tl.int64) // pool
    col = block // slots
    page = tl.load(pages + row * row_stride + col)
    loc = page.to(tl.int64) * slots + (block - col * slots)
    return req, ws, (block * pool).to(tl.int32), loc


@triton.jit
def _load_tile(starts, requests, WIDTH: tl.constexpr):
    first = tl.program_id(0).to(tl.int64) * WIDTH
    rows = first + tl.arange(0, WIDTH).to(tl.int64)
    return (
        first,
        rows,
        tl.load(starts + rows).to(tl.int32),
        tl.load(requests + rows),
    )


@triton.jit
def _store_plan(rows, req_out, ws_out, tail_out, loc_out, req, ws, tail, loc):
    tl.store(req_out + rows, req)
    tl.store(ws_out + rows, ws)
    tl.store(tail_out + rows, tail)
    tl.store(loc_out + rows, loc)


@triton.jit(
    do_not_specialize=_RUNTIME_ARGS,
    do_not_specialize_on_alignment=_RUNTIME_ARGS,
)
def _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v0(
    starts,
    requests,
    pages,
    req0,
    start0,
    tail0,
    loc0,
    req1,
    start1,
    tail1,
    loc1,
    req2,
    start2,
    tail2,
    loc2,
    req3,
    start3,
    tail3,
    loc3,
    bs,
    row_stride,
    pool,
    slots,
    has_fourth,
    WIDTH: tl.constexpr,
):
    pool64 = pool.to(tl.int64)
    slots64 = slots.to(tl.int64)
    outputs = (
        (req0, start0, tail0, loc0),
        (req1, start1, tail1, loc1),
        (req2, start2, tail2, loc2),
        (req3, start3, tail3, loc3),
    )
    if WIDTH > 1:
        _, rows, ws, ids = _load_tile(starts, requests, WIDTH)
        block = (ws.to(tl.int64) // pool64).to(tl.int32)
        col, offset = _page_index(block, slots64)
        page = tl.load(pages + rows * row_stride + col).to(tl.int64)
        locations = page * slots64 + offset
        tails = (block * pool64).to(tl.int32)
        values = (ids, ws, tails, locations)
        for plan in tl.static_range(3):
            _store_plan(rows, *outputs[plan], *values)
        if has_fourth:
            _store_plan(rows, *outputs[3], *values)
        return

    start, end, step = _row_range(bs)
    for row in range(start, end, step):
        row_values = _read_row(
            starts, requests, pages, row, row_stride, pool64, slots64
        )
        for plan in tl.static_range(3):
            _store_plan(row, *outputs[plan], *row_values)
        if has_fourth:
            _store_plan(row, *outputs[3], *row_values)


if _VERSION == "v1":
    import triton.experimental.tle as tle

    _BURST = tl.constexpr(_BURST_ROWS)

    @triton.jit
    def _read_burst(ws, pages, base, row_stride, pool, slots, loc, tails):
        # Issue all eight page reads before updating either UB tensor.
        starts = ()
        for i in tl.static_range(_BURST):
            starts += (tle.dsa.extract_element(ws, [base + i]),)

        page_offsets = ()
        slot_offsets = ()
        burst_tails = ()
        for j in tl.static_range(_BURST):
            block = starts[j].to(tl.int64) // pool
            col, slot = _page_index(block, slots)
            burst_tails += ((block * pool).to(tl.int32),)
            page_offsets += ((base + j) * row_stride + col,)
            slot_offsets += (slot,)

        page_ids = ()
        for k in tl.static_range(_BURST):
            page_ids += (tl.load(pages + page_offsets[k]).to(tl.int64),)

        for u in tl.static_range(_BURST):
            location = page_ids[u] * slots + slot_offsets[u]
            loc = tle.dsa.insert_slice(
                loc, location[None], [base + u], [1], [1]
            )
            tails = tle.dsa.insert_slice(
                tails, burst_tails[u][None], [base + u], [1], [1]
            )

        return loc, tails

    @triton.jit
    def _gather_locations(
        ws, pages, first, row_stride, pool, slots, WIDTH: tl.constexpr
    ):
        loc = tle.dsa.to_tensor(
            tle.dsa.alloc([WIDTH], tl.int64, tle.dsa.ascend.UB)
        )
        tails = tle.dsa.to_tensor(
            tle.dsa.alloc([WIDTH], tl.int32, tle.dsa.ascend.UB)
        )
        # Lane times row stride can exceed INT32_MAX even for a short tile.
        stride64 = row_stride.to(tl.int64)
        tile_pages = pages + first * stride64
        for base in range(0, WIDTH, _BURST):
            loc, tails = _read_burst(
                ws, tile_pages, base, stride64, pool, slots, loc, tails
            )
        return loc, tails

    @triton.jit(
        do_not_specialize=_RUNTIME_ARGS,
        do_not_specialize_on_alignment=_RUNTIME_ARGS,
    )
    def _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v1(
        starts,
        requests,
        pages,
        req0,
        start0,
        tail0,
        loc0,
        req1,
        start1,
        tail1,
        loc1,
        req2,
        start2,
        tail2,
        loc2,
        req3,
        start3,
        tail3,
        loc3,
        bs,
        row_stride,
        pool,
        slots,
        has_fourth,
        WIDTH: tl.constexpr,
    ):
        pool64 = pool.to(tl.int64)
        slots64 = slots.to(tl.int64)
        outputs = (
            (req0, start0, tail0, loc0),
            (req1, start1, tail1, loc1),
            (req2, start2, tail2, loc2),
            (req3, start3, tail3, loc3),
        )
        if WIDTH > 1:
            first, rows, ws, ids = _load_tile(starts, requests, WIDTH)
            locations, tails = _gather_locations(
                ws, pages, first, row_stride, pool64, slots64, WIDTH
            )
            values = (ids, ws, tails, locations)
            for plan in tl.static_range(3):
                _store_plan(rows, *outputs[plan], *values)
            if has_fourth:
                _store_plan(rows, *outputs[3], *values)
            return

        start, end, step = _row_range(bs)
        for row in range(start, end, step):
            row_values = _read_row(
                starts, requests, pages, row, row_stride, pool64, slots64
            )
            for plan in tl.static_range(3):
                _store_plan(row, *outputs[plan], *row_values)
            if has_fourth:
                _store_plan(row, *outputs[3], *row_values)


@cache
def _vector_cores(device_index):
    return torch.npu.get_device_properties(device_index).vector_core_num


def _tile_width(bs, device_index):
    # Vector stores require full tiles. Other batches use the row loop.
    if bs <= _BURST_ROWS or bs % _BURST_ROWS:
        return 1

    # v0 favors parallel gathers. v1 can gather a cache line in the UB.
    core_capacity = _vector_cores(device_index) * _BURST_ROWS
    threshold = core_capacity if _VERSION == "v0" else _CACHE_LINE_ROWS
    width = _BURST_ROWS
    if bs >= threshold and bs % (2 * _BURST_ROWS) == 0:
        width = 2 * _BURST_ROWS
        if bs > max(2 * threshold, core_capacity) and bs % (2 * width) == 0:
            width *= 2
    return width if bs // width <= _MAX_GRID else 1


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
    """Update three or four plans in place.

    Vectors and page-table columns must have unit stride.
    Each row needs a valid page. Different output fields must not overlap.
    Page-table rows may include padding. Avoid shifted input/output aliases.
    """
    bs = write_start.shape[0]
    if bs == 0:
        return
    has_fourth = req_out3 is not None
    assert has_fourth == (
        write_start_out3 is not None
        and tail_logical_start_out3 is not None
        and write_loc_out3 is not None
    ), "fourth decode plan outputs must be all set or all None"

    width = _tile_width(bs, write_start.device.index)
    grid = (min(bs // width, _MAX_GRID),)
    if _VERSION == "v0":
        kernel = _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v0
    else:
        kernel = _update_kpool_write_plan_cuda_graph_multi_decode_kernel_v1
    kernel[grid](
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
        bs,
        real_page_table.stride(0),
        pool_size,
        slots_per_page,
        int(has_fourth),
        WIDTH=width,
    )


__all__ = ["update_kpool_write_plan_cuda_graph_multi_decode"]

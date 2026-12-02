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

"""Ascend v0/v1/v2 implementations of ragged K-pool layouts."""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_tile(
    page_table_ptr,
    pooled_lengths_ptr,
    concat_pages_ptr,
    key_starts_ptr,
    key_ends_ptr,
    row_index,
    tile_start,
    page_start,
    query_start,
    row_page_count,
    row_query_count,
    table_width,
    SLOTS_PER_PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    element_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
    page_ids = tl.load(
        page_table_ptr + row_index * table_width + element_offsets,
        element_offsets < row_page_count,
        other=0,
    )
    tl.store(
        concat_pages_ptr + page_start + element_offsets,
        page_ids,
        element_offsets < row_page_count,
    )
    query_lengths = tl.load(
        pooled_lengths_ptr + query_start + element_offsets,
        element_offsets < row_query_count,
        other=0,
    )
    key_start = page_start * SLOTS_PER_PAGE
    tl.store(
        key_starts_ptr + query_start + element_offsets,
        key_start,
        element_offsets < row_query_count,
    )
    tl.store(
        key_ends_ptr + query_start + element_offsets,
        key_start + query_lengths,
        element_offsets < row_query_count,
    )


# Layout dimensions vary with the planner; specialize only tile configuration
# and slots-per-page, matching the reference's treatment of the row stride.
@triton.jit(
    do_not_specialize=["table_width", "tile_stride"],
    do_not_specialize_on_alignment=[
        "page_offsets_ptr",
        "page_counts_ptr",
        "query_offsets_ptr",
        "query_counts_ptr",
        "pooled_lengths_ptr",
    ],
)
def _ragged_tiled(
    page_table_ptr,
    page_offsets_ptr,
    page_counts_ptr,
    query_offsets_ptr,
    query_counts_ptr,
    pooled_lengths_ptr,
    concat_pages_ptr,
    key_starts_ptr,
    key_ends_ptr,
    table_width,
    SLOTS_PER_PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    tile_stride,
    REPEAT_TILES: tl.constexpr,
):
    row_index = tl.program_id(0)
    first_offset = tl.program_id(1) * BLOCK_SIZE
    row_page_count = tl.load(page_counts_ptr + row_index)
    row_query_count = tl.load(query_counts_ptr + row_index)
    page_start = tl.load(page_offsets_ptr + row_index)
    query_start = tl.load(query_offsets_ptr + row_index)
    if REPEAT_TILES:
        for tile_start in tl.range(
            first_offset,
            tl.maximum(row_page_count, row_query_count),
            tile_stride,
        ):
            _copy_tile(
                page_table_ptr,
                pooled_lengths_ptr,
                concat_pages_ptr,
                key_starts_ptr,
                key_ends_ptr,
                row_index,
                tile_start,
                page_start,
                query_start,
                row_page_count,
                row_query_count,
                table_width,
                SLOTS_PER_PAGE,
                BLOCK_SIZE,
            )
    else:
        if first_offset < tl.maximum(row_page_count, row_query_count):
            _copy_tile(
                page_table_ptr,
                pooled_lengths_ptr,
                concat_pages_ptr,
                key_starts_ptr,
                key_ends_ptr,
                row_index,
                first_offset,
                page_start,
                query_start,
                row_page_count,
                row_query_count,
                table_width,
                SLOTS_PER_PAGE,
                BLOCK_SIZE,
            )


@triton.jit
def _copy_tile_ascend(
    page_table_ptr,
    pooled_lengths_ptr,
    concat_pages_ptr,
    key_starts_ptr,
    key_ends_ptr,
    row_index,
    tile_start,
    page_start,
    query_start,
    row_page_count,
    row_query_count,
    table_width,
    SLOTS_PER_PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    element_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
    if tile_start < row_page_count:
        page_ids = tl.load(
            page_table_ptr + row_index * table_width + element_offsets,
            element_offsets < row_page_count,
            other=0,
        )
        tl.store(
            concat_pages_ptr + page_start + element_offsets,
            page_ids,
            element_offsets < row_page_count,
        )
    if tile_start < row_query_count:
        query_lengths = tl.load(
            pooled_lengths_ptr + query_start + element_offsets,
            element_offsets < row_query_count,
            other=0,
        )
        key_start = page_start * SLOTS_PER_PAGE
        tl.store(
            key_starts_ptr + query_start + element_offsets,
            key_start,
            element_offsets < row_query_count,
        )
        tl.store(
            key_ends_ptr + query_start + element_offsets,
            key_start + query_lengths,
            element_offsets < row_query_count,
        )


@triton.jit(
    do_not_specialize=["total_pages", "total_queries"],
    do_not_specialize_on_alignment=["pooled_lengths_ptr"],
)
def _ragged_single(
    page_table_ptr,
    pooled_lengths_ptr,
    concat_pages_ptr,
    key_starts_ptr,
    key_ends_ptr,
    total_pages,
    total_queries,
    BLOCK_SIZE: tl.constexpr,
):
    # For one valid ragged row both exclusive prefixes are zero, and its
    # counts equal the already available totals. Pass those counts at runtime
    # to remove four GM loads without compiling a kernel for every total_pages/total_queries.
    tile_start = tl.program_id(0) * BLOCK_SIZE
    _copy_tile_ascend(
        page_table_ptr,
        pooled_lengths_ptr,
        concat_pages_ptr,
        key_starts_ptr,
        key_ends_ptr,
        0,
        tile_start,
        0,
        0,
        total_pages,
        total_queries,
        0,
        0,
        BLOCK_SIZE,
    )


@triton.jit(
    do_not_specialize=["row_count"],
    do_not_specialize_on_alignment=[
        "query_offsets_ptr",
        "query_counts_ptr",
        "pooled_lengths_ptr",
    ],
)
def _ragged_decode(
    page_table_ptr,
    query_offsets_ptr,
    query_counts_ptr,
    pooled_lengths_ptr,
    concat_pages_ptr,
    key_starts_ptr,
    key_ends_ptr,
    row_count,
    SLOTS_PER_PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # table_width=1 and total_pages=row_count imply one page per valid ragged row.
    first_row = tl.program_id(0) * BLOCK_SIZE
    row_offsets = tl.arange(0, BLOCK_SIZE)
    valid_rows = tl.minimum(row_count - first_row, BLOCK_SIZE)
    group_query_counts = tl.load(
        query_counts_ptr + first_row + row_offsets,
        row_offsets < valid_rows,
        other=1,
    )
    uniform_queries = (
        tl.min(tl.where(row_offsets < valid_rows, group_query_counts, 1), 0)
        == 1
    )
    uniform_queries &= (
        tl.max(tl.where(row_offsets < valid_rows, group_query_counts, 1), 0)
        == 1
    )
    if uniform_queries:
        # The query prefix is contiguous within this group. Use scalar bases
        # and contiguous offsets, avoiding vector gather/scatter lowering.
        query_start = tl.load(query_offsets_ptr + first_row)
        page_ids = tl.load(
            page_table_ptr + first_row + row_offsets,
            row_offsets < valid_rows,
            other=0,
        )
        query_lengths = tl.load(
            pooled_lengths_ptr + query_start + row_offsets,
            row_offsets < valid_rows,
            other=0,
        )
        key_start = (first_row + row_offsets) * SLOTS_PER_PAGE
        tl.store(
            concat_pages_ptr + first_row + row_offsets,
            page_ids,
            row_offsets < valid_rows,
        )
        tl.store(
            key_starts_ptr + query_start + row_offsets,
            key_start,
            row_offsets < valid_rows,
        )
        tl.store(
            key_ends_ptr + query_start + row_offsets,
            key_start + query_lengths,
            row_offsets < valid_rows,
        )
    else:
        # Shape metadata does not guarantee uniform query counts. Preserve
        # general ragged semantics using scalar row bases on the device.
        for row_index in tl.range(first_row, first_row + valid_rows):
            row_query_count = tl.load(query_counts_ptr + row_index)
            query_start = tl.load(query_offsets_ptr + row_index)
            for tile_start in tl.range(0, tl.maximum(1, row_query_count), 128):
                _copy_tile_ascend(
                    page_table_ptr,
                    pooled_lengths_ptr,
                    concat_pages_ptr,
                    key_starts_ptr,
                    key_ends_ptr,
                    row_index,
                    tile_start,
                    row_index,
                    query_start,
                    1,
                    row_query_count,
                    1,
                    SLOTS_PER_PAGE,
                    128,
                )


@triton.jit(
    do_not_specialize=["table_width", "tile_stride"],
    do_not_specialize_on_alignment=[
        "page_offsets_ptr",
        "page_counts_ptr",
        "query_offsets_ptr",
        "query_counts_ptr",
        "pooled_lengths_ptr",
    ],
)
def _ragged_tiled_ascend(
    page_table_ptr,
    page_offsets_ptr,
    page_counts_ptr,
    query_offsets_ptr,
    query_counts_ptr,
    pooled_lengths_ptr,
    concat_pages_ptr,
    key_starts_ptr,
    key_ends_ptr,
    table_width,
    SLOTS_PER_PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    tile_stride,
    REPEAT_TILES: tl.constexpr,
):
    row_index = tl.program_id(0)
    first_offset = tl.program_id(1) * BLOCK_SIZE
    row_page_count = tl.load(page_counts_ptr + row_index)
    row_query_count = tl.load(query_counts_ptr + row_index)
    page_start = tl.load(page_offsets_ptr + row_index)
    query_start = tl.load(query_offsets_ptr + row_index)
    if REPEAT_TILES:
        for tile_start in tl.range(
            first_offset,
            tl.maximum(row_page_count, row_query_count),
            tile_stride,
        ):
            _copy_tile_ascend(
                page_table_ptr,
                pooled_lengths_ptr,
                concat_pages_ptr,
                key_starts_ptr,
                key_ends_ptr,
                row_index,
                tile_start,
                page_start,
                query_start,
                row_page_count,
                row_query_count,
                table_width,
                SLOTS_PER_PAGE,
                BLOCK_SIZE,
            )
    else:
        if first_offset < tl.maximum(row_page_count, row_query_count):
            _copy_tile_ascend(
                page_table_ptr,
                pooled_lengths_ptr,
                concat_pages_ptr,
                key_starts_ptr,
                key_ends_ptr,
                row_index,
                first_offset,
                page_start,
                query_start,
                row_page_count,
                row_query_count,
                table_width,
                SLOTS_PER_PAGE,
                BLOCK_SIZE,
            )


def kpool_build_ragged_layout(
    full_page_table,
    cu_pages_excl,
    ragged_pool_pages,
    cu_q_len_excl,
    ragged_q_len,
    pooled_seq_lens_expanded,
    slots_per_page,
    total_pool_pages,
    total_q,
):
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v0")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    pages = torch.empty(
        (total_pool_pages,),
        dtype=full_page_table.dtype,
        device=full_page_table.device,
    )
    key_starts = torch.empty(
        (total_q,), dtype=torch.int32, device=full_page_table.device
    )
    key_ends = torch.empty_like(key_starts)
    row_count = cu_pages_excl.shape[0]
    table_width = full_page_table.shape[1]
    if row_count == 0 or (total_pool_pages == 0 and total_q == 0):
        return pages, key_starts, key_ends
    if version in ("v1", "v2"):
        if version == "v2" and row_count == 1:
            max_output_count = max(total_pool_pages, total_q)
            block_size = min(
                4096, max(8, triton.next_power_of_2(max_output_count))
            )
            _ragged_single[(triton.cdiv(max_output_count, block_size),)](
                full_page_table,
                pooled_seq_lens_expanded,
                pages,
                key_starts,
                key_ends,
                total_pool_pages,
                total_q,
                block_size,
            )
            return pages, key_starts, key_ends
        if (
            row_count >= 16
            and table_width == 1
            and total_pool_pages == row_count
            and total_q == row_count
        ):
            _ragged_decode[(triton.cdiv(row_count, 64),)](
                full_page_table,
                cu_q_len_excl,
                ragged_q_len,
                pooled_seq_lens_expanded,
                pages,
                key_starts,
                key_ends,
                row_count,
                slots_per_page,
                64,
            )
            return pages, key_starts, key_ends
        block_size = 4096 if total_q >= 1024 else 128
        if table_width <= 8 and total_q <= 8:
            block_size = 8
        tile_upper_bound = triton.cdiv(max(table_width, total_q), block_size)
        tiles_per_row = min(tile_upper_bound, max(1, 32 // row_count))
        _ragged_tiled_ascend[(row_count, tiles_per_row)](
            full_page_table,
            cu_pages_excl,
            ragged_pool_pages,
            cu_q_len_excl,
            ragged_q_len,
            pooled_seq_lens_expanded,
            pages,
            key_starts,
            key_ends,
            table_width,
            slots_per_page,
            block_size,
            tiles_per_row * block_size,
            tiles_per_row < tile_upper_bound,
        )
        return pages, key_starts, key_ends
    # The host reads metadata and existing totals, never device planner values.
    # Bound the number of programs instead of launching O(row_count * total_q).
    block_size = 512 if total_q >= 1024 else 128
    tile_upper_bound = triton.cdiv(max(table_width, total_q), block_size)
    tiles_per_row = min(tile_upper_bound, max(1, 32 // row_count))
    _ragged_tiled[(row_count, tiles_per_row)](
        full_page_table,
        cu_pages_excl,
        ragged_pool_pages,
        cu_q_len_excl,
        ragged_q_len,
        pooled_seq_lens_expanded,
        pages,
        key_starts,
        key_ends,
        table_width,
        slots_per_page,
        block_size,
        tiles_per_row * block_size,
        tiles_per_row < tile_upper_bound,
    )
    return pages, key_starts, key_ends


__all__ = ["kpool_build_ragged_layout"]

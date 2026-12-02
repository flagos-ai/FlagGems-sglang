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

"""Hygon v0/v1/v2 implementations of ragged K-pool layouts."""

import os
from importlib import import_module, metadata
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from packaging.version import InvalidVersion, Version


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


def _has_hcu_tle_raw():
    """Enable raw.call on FlagTree >= 0.7.1a1 with the HCU runtime."""
    try:
        installed = Version(metadata.version("flagtree"))
    except (metadata.PackageNotFoundError, InvalidVersion):
        return False
    if Version(installed.public) < Version("0.7.1a1"):
        return False
    try:
        backend = import_module("triton._flagtree_backend")
        if backend.FLAGTREE_BACKEND != "hcu":
            return False
        extension = import_module("triton.experimental.tle")
        if "raw.call" not in extension.get_supported_primitives():
            return False
        if not extension.is_tle_supported(("raw.call",)):
            return False
        language = import_module("triton.experimental.tle.language.raw")
        runtime = import_module("triton.experimental.tle.raw.hcu.runtime")
        return hasattr(runtime, "HCUJITFunction") and callable(
            getattr(language, "call", None)
        )
    except (ImportError, AttributeError):
        return False


_USE_HCU_RAW = _has_hcu_tle_raw()
if _USE_HCU_RAW:
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="KPoolI32",
    )
    def _hcu_layout_i32(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="KPoolI64",
    )
    def _hcu_layout_i64(*args): ...

    @triton.jit(
        do_not_specialize=[
            "row_count",
            "table_width",
            "total_pages",
            "total_queries",
        ],
        do_not_specialize_on_alignment=[
            "page_table_ptr",
            "page_offsets_ptr",
            "query_offsets_ptr",
            "pooled_lengths_ptr",
            "concat_pages_ptr",
            "key_starts_ptr",
            "key_ends_ptr",
        ],
    )
    def _ragged_raw(
        page_table_ptr,
        page_offsets_ptr,
        query_offsets_ptr,
        pooled_lengths_ptr,
        concat_pages_ptr,
        key_starts_ptr,
        key_ends_ptr,
        row_count,
        table_width,
        total_pages,
        total_queries,
        SLOTS_PER_PAGE: tl.constexpr,
        PAGE_IDS_INT64: tl.constexpr,
    ):
        if PAGE_IDS_INT64:
            tle_raw.call(
                _hcu_layout_i64,
                [
                    page_table_ptr,
                    page_offsets_ptr,
                    query_offsets_ptr,
                    pooled_lengths_ptr,
                    concat_pages_ptr,
                    key_starts_ptr,
                    key_ends_ptr,
                    row_count,
                    table_width,
                    total_pages,
                    total_queries,
                    SLOTS_PER_PAGE,
                ],
            )
        else:
            tle_raw.call(
                _hcu_layout_i32,
                [
                    page_table_ptr,
                    page_offsets_ptr,
                    query_offsets_ptr,
                    pooled_lengths_ptr,
                    concat_pages_ptr,
                    key_starts_ptr,
                    key_ends_ptr,
                    row_count,
                    table_width,
                    total_pages,
                    total_queries,
                    SLOTS_PER_PAGE,
                ],
            )


_hcu_compiled = {}


@triton.jit
def _copy_tile_gpu(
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
    REUSE_SHARED_BUFFERS: tl.constexpr,
):
    element_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
    page_buffer = tle.gpu.alloc(
        [BLOCK_SIZE],
        page_table_ptr.dtype.element_ty,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    length_buffer = tle.gpu.alloc(
        [BLOCK_SIZE],
        tl.int32,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(
        page_table_ptr + row_index * table_width + element_offsets,
        page_buffer,
        [BLOCK_SIZE],
        mask=element_offsets < row_page_count,
    )
    tle.gpu.copy(
        pooled_lengths_ptr + query_start + element_offsets,
        length_buffer,
        [BLOCK_SIZE],
        mask=element_offsets < row_query_count,
    )
    # All threads must finish producing shared data before any consume it.
    # debug_barrier is Triton's block-wide synchronization primitive.
    tl.debug_barrier()
    tle.gpu.copy(
        page_buffer,
        concat_pages_ptr + page_start + element_offsets,
        [BLOCK_SIZE],
        mask=element_offsets < row_page_count,
    )
    query_lengths = tl.load(
        tle.gpu.local_ptr(length_buffer, (tl.arange(0, BLOCK_SIZE),))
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
    if REUSE_SHARED_BUFFERS:
        # Readers must finish before the next iteration overwrites this LDS.
        tl.debug_barrier()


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
def _ragged_tle(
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
            _copy_tile_gpu(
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
                True,
            )
    else:
        if first_offset < tl.maximum(row_page_count, row_query_count):
            _copy_tile_gpu(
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
                False,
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
        if _USE_HCU_RAW:
            warps = 1
            grid = (triton.cdiv(max(total_pool_pages, total_q), warps * 64),)
            kernel_args = (
                full_page_table,
                cu_pages_excl,
                cu_q_len_excl,
                pooled_seq_lens_expanded,
                pages,
                key_starts,
                key_ends,
                row_count,
                table_width,
                total_pool_pages,
                total_q,
                slots_per_page,
                full_page_table.dtype == torch.int64,
            )
            # Stage counts 1 and 2 generate identical code for this Raw body.
            # Both versions use one configuration until a distinct v2 wins.
            options = dict(num_warps=warps, num_stages=1)
            # Shape values are runtime arguments: reuse code across layouts.
            # Cache code only, never tensors; CompiledKernel gets the current
            # stream on each invocation and accepts the fresh pointer arguments.
            cache_key = (
                full_page_table.device,
                full_page_table.dtype,
                slots_per_page,
            )
            compiled_kernel = _hcu_compiled.get(cache_key)
            if compiled_kernel is not None:
                compiled_kernel[(grid[0], 1, 1)](*kernel_args)
            else:
                _hcu_compiled[cache_key] = _ragged_raw[grid](
                    *kernel_args, **options
                )
            return pages, key_starts, key_ends
        block_size = 256 if total_q >= 1024 else 128
        tile_upper_bound = triton.cdiv(max(table_width, total_q), block_size)
        tiles_per_row = min(tile_upper_bound, max(1, 32 // row_count))
        _ragged_tle[(row_count, tiles_per_row)](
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
            num_warps=4,
        )
        return pages, key_starts, key_ends
    # The host reads metadata and existing totals, never device planner values.
    # Bound the number of programs instead of launching O(row_count * total_q).
    block_size = 256 if total_q >= 1024 else 128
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
        num_warps=4,
    )
    return pages, key_starts, key_ends


__all__ = ["kpool_build_ragged_layout"]

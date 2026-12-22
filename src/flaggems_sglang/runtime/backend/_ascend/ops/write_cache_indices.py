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


"""Ascend request-token index writer."""

import os
from functools import lru_cache

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_sglang.ops.write_cache_indices import (
    _launch_prepared as _golden_launch,
)


@triton.jit
def _copy_segment(
    source,
    destination,
    source_start,
    destination_start,
    length,
    TILE_SIZE: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    positions = tl.program_id(1) * TILE_SIZE + tl.arange(0, TILE_SIZE)
    source_offsets = source_start + positions
    if USE_TLE:
        valid_count = tl.minimum(
            TILE_SIZE, length - tl.program_id(1) * TILE_SIZE
        ).to(tl.int32)
        if valid_count > 0:
            buffer = tle.dsa.alloc(
                [TILE_SIZE], source.dtype.element_ty, tle.dsa.ascend.UB
            )
            tle.dsa.copy(source + source_offsets, buffer, [valid_count])
            values = tle.dsa.to_tensor(buffer).to(destination.dtype.element_ty)
            tl.store(
                destination + destination_start + positions,
                values,
                positions < length,
            )
    else:
        values = tl.load(
            source + source_offsets, positions < length, other=0
        ).to(destination.dtype.element_ty)
        tl.store(
            destination + destination_start + positions,
            values,
            positions < length,
        )


@triton.jit
def _write_request_tiles(
    table,
    request_rows,
    prefix_pointers,
    prefix_lengths,
    sequence_lengths,
    extend_lengths,
    cache_indices,
    table_width,
    batch_size,
    PREFIX_TILE: tl.constexpr,
    EXTEND_TILE: tl.constexpr,
    UNIFORM_EXTEND: tl.constexpr,
    UNIFORM_PREFIX: tl.constexpr,
    USE_TLE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    USE_INT32_OFFSETS: tl.constexpr,
    NP2_BATCH: tl.constexpr = 1,
):
    offset_type: tl.constexpr = tl.int32 if USE_INT32_OFFSETS else tl.int64
    for inner_request in range(ROWS_PER_PROGRAM):
        request_index = tl.program_id(0) * ROWS_PER_PROGRAM + inner_request
        if request_index < batch_size:
            table_row = tl.load(request_rows + request_index).to(offset_type)
            if UNIFORM_PREFIX >= 0:
                prefix_length = tl.full((), UNIFORM_PREFIX, offset_type)
            else:
                prefix_length = tl.load(prefix_lengths + request_index).to(
                    offset_type
                )
            if UNIFORM_EXTEND >= 0:
                extend_length = tl.full((), UNIFORM_EXTEND, offset_type)
                cache_start = request_index.to(offset_type) * UNIFORM_EXTEND
            else:
                extend_length = tl.load(extend_lengths + request_index).to(
                    offset_type
                )
                previous_requests = tl.arange(0, NP2_BATCH)
                cache_start = tl.sum(
                    tl.load(
                        extend_lengths + previous_requests,
                        previous_requests < request_index,
                        other=0,
                    ).to(offset_type),
                    0,
                )
            if UNIFORM_PREFIX != 0:
                prefix_data = tl.load(prefix_pointers + request_index).to(
                    tl.pointer_type(tl.int64)
                )
                _copy_segment(
                    prefix_data,
                    table,
                    0,
                    table_row * table_width,
                    prefix_length,
                    PREFIX_TILE,
                    USE_TLE,
                )
            if UNIFORM_EXTEND != 0:
                _copy_segment(
                    cache_indices,
                    table,
                    cache_start,
                    table_row * table_width + prefix_length,
                    extend_length,
                    EXTEND_TILE,
                    USE_TLE,
                )


def _summarize_lengths(cpu_tensor: torch.Tensor) -> tuple[int, int]:
    count = cpu_tensor.numel()
    if count == 0:
        return 0, 0
    if count <= 512:
        values = cpu_tensor.tolist()
        return min(values), max(values)
    minimum, maximum = torch.aminmax(cpu_tensor)
    return int(minimum.item()), int(maximum.item())


def write_cache_indices(
    out_cache_loc,
    req_pool_indices_tensor,
    req_pool_indices_cpu,
    prefix_lens_tensor,
    prefix_lens_cpu,
    seq_lens_tensor,
    seq_lens_cpu,
    extend_lens_tensor,
    extend_lens_cpu,
    prefix_tensors,
    req_to_token_pool,
):
    if req_pool_indices_tensor.numel() == 0:
        return
    min_prefix, max_prefix = _summarize_lengths(prefix_lens_cpu)
    if max_prefix == 0:
        prefix_pointers = req_pool_indices_tensor
    else:
        prefix_pointers = torch.tensor(
            [tensor.data_ptr() for tensor in prefix_tensors],
            device="cpu",
            dtype=torch.uint64,
            pin_memory=True,
        ).to(req_to_token_pool.device, non_blocking=True)
    min_extend, max_extend = _summarize_lengths(extend_lens_cpu)
    kernel_args = (
        req_to_token_pool.req_to_token,
        req_pool_indices_tensor,
        prefix_pointers,
        prefix_lens_tensor,
        seq_lens_tensor,
        extend_lens_tensor,
        out_cache_loc,
        req_to_token_pool.req_to_token.shape[1],
    )
    _launch_with_bounds(
        kernel_args,
        req_pool_indices_tensor.numel(),
        min_prefix,
        max_prefix,
        min_extend,
        max_extend,
        prefix_lens_cpu,
        seq_lens_cpu,
        extend_lens_cpu,
    )


def _launch_with_bounds(
    kernel_args,
    batch_size,
    min_prefix,
    max_prefix,
    min_extend,
    max_extend,
    prefix_lens_cpu,
    seq_lens_cpu,
    extend_lens_cpu,
):
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    plan = _select_launch(
        batch_size,
        min_prefix,
        max_prefix,
        min_extend,
        max_extend,
        version,
    )
    if plan is None:
        _golden_launch(
            kernel_args, prefix_lens_cpu, seq_lens_cpu, extend_lens_cpu
        )
        return
    grid, settings, narrow_candidate = plan
    # Every valid table/cache offset must fit before narrowing to int32.
    use_int32_offsets = (
        narrow_candidate
        and kernel_args[0].numel() < 2**31
        and kernel_args[6].numel() < 2**31
    )
    _write_request_tiles[grid](
        *kernel_args,
        *settings,
        use_int32_offsets,
        triton.next_power_of_2(batch_size),
    )


def _launch_prepared(
    kernel_args, prefix_lens_cpu, seq_lens_cpu, extend_lens_cpu
):
    batch_size = kernel_args[1].numel()
    if batch_size == 0:
        return
    min_prefix, max_prefix = _summarize_lengths(prefix_lens_cpu)
    min_extend, max_extend = _summarize_lengths(extend_lens_cpu)
    _launch_with_bounds(
        kernel_args,
        batch_size,
        min_prefix,
        max_prefix,
        min_extend,
        max_extend,
        prefix_lens_cpu,
        seq_lens_cpu,
        extend_lens_cpu,
    )


@lru_cache(maxsize=128)
def _select_launch(
    batch_size,
    minimum_prefix,
    maximum_prefix,
    minimum_extend,
    maximum_extend,
    version,
):
    maximum_segment = max(maximum_prefix, maximum_extend)
    if maximum_segment == 0:
        return None
    uniform_prefix = maximum_prefix if minimum_prefix == maximum_prefix else -1
    uniform_extend = maximum_extend if minimum_extend == maximum_extend else -1
    uniform_lengths = uniform_prefix >= 0 and uniform_extend >= 0
    # The vector core benefits from a few larger blocks per request.
    tile_limit = 2048 if batch_size <= 2 else 4096
    if version != "v0" and batch_size == 2 and maximum_segment >= 4096:
        tile_limit = 4096
    if maximum_segment >= 32768:
        tile_limit = 8192 if version != "v0" else 4096
    prefix_tile = min(
        tile_limit, 1 << (max(1, maximum_prefix) - 1).bit_length()
    )
    extend_tile = min(
        tile_limit, 1 << (max(1, maximum_extend) - 1).bit_length()
    )
    # Group small rows to reduce vector-core scheduling overhead.
    request_group = 1
    if uniform_lengths and batch_size >= 128 and maximum_segment <= 4:
        request_group = 8
    elif uniform_lengths and batch_size >= 32:
        request_group = 4 if maximum_segment <= 4 else 2
    column_blocks = max(
        1,
        (maximum_prefix + prefix_tile - 1) // prefix_tile,
        (maximum_extend + extend_tile - 1) // extend_tile,
    )
    # TLE uses bounded contiguous DMA transfers on uniform-length batches.
    use_tle = (
        version != "v0"
        and uniform_lengths
        and (maximum_segment >= 512 or batch_size >= 128)
    )
    if batch_size >= 4 and maximum_prefix >= 4096 and maximum_extend > 0:
        use_tle = False
    grid = ((batch_size + request_group - 1) // request_group, column_blocks)
    settings = (
        batch_size,
        prefix_tile,
        extend_tile,
        uniform_extend,
        uniform_prefix,
        use_tle,
        request_group,
    )
    return grid, settings, batch_size >= 32 and not uniform_lengths


__all__ = ["write_cache_indices"]

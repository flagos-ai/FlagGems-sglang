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


"""Backend request-token index writer."""

import os
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.raw import dialect

from flaggems_sglang.ops.write_cache_indices import (
    write_req_to_token_pool_triton,
)
from flaggems_sglang.utils import libentry

# Cache compiled entry points with the repository runtime utility.
_cached_golden = libentry()(write_req_to_token_pool_triton)


def _golden_launch(
    kernel_args, prefix_lens_cpu, seq_lens_cpu, extend_lens_cpu
):
    _cached_golden[(kernel_args[1].numel(),)](*kernel_args)


@libentry()
@triton.jit
def _write_tiles(
    table,
    request_rows,
    prefix_pointers,
    prefix_lengths,
    sequence_lengths,
    extend_lengths,
    cache_indices,
    table_width,
    batch_size,
    BLOCK_SIZE: tl.constexpr,
    UNIFORM_EXTEND: tl.constexpr,
    FUSE_SEGMENTS: tl.constexpr,
    USE_INT32_OFFSETS: tl.constexpr,
    HAS_PREFIX: tl.constexpr = True,
    NP2_BATCH: tl.constexpr = 1,
):
    offset_type: tl.constexpr = tl.int32 if USE_INT32_OFFSETS else tl.int64
    request_index = tl.program_id(0)
    table_row = tl.load(request_rows + request_index).to(offset_type)
    if HAS_PREFIX:
        prefix_length = tl.load(prefix_lengths + request_index).to(offset_type)
        prefix_data = tl.load(prefix_pointers + request_index).to(
            tl.pointer_type(tl.int64)
        )
    else:
        prefix_length = tl.full((), 0, offset_type)
    sequence_length = tl.load(sequence_lengths + request_index).to(offset_type)
    if UNIFORM_EXTEND >= 0:
        # The existing CPU mirror identifies batches with equal extend lengths.
        cache_start = request_index.to(offset_type) * UNIFORM_EXTEND
    else:
        previous_requests = tl.arange(0, NP2_BATCH)
        previous_lengths = tl.load(
            extend_lengths + previous_requests,
            previous_requests < request_index,
            other=0,
        )
        cache_start = tl.sum(previous_lengths.to(offset_type), 0)
    positions = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if not HAS_PREFIX:
        extend_values = tl.load(
            cache_indices + cache_start + positions,
            positions < sequence_length,
            other=0,
        )
        tl.store(
            table + table_row * table_width + positions,
            extend_values.to(table.dtype.element_ty),
            positions < sequence_length,
        )
    elif FUSE_SEGMENTS:
        prefix_values = tl.load(
            prefix_data + positions, positions < prefix_length, other=0
        )
        extend_values = tl.load(
            cache_indices + cache_start + (positions - prefix_length),
            (positions >= prefix_length) & (positions < sequence_length),
            other=0,
        )
        values = tl.where(
            positions < prefix_length, prefix_values, extend_values
        )
        tl.store(
            table + table_row * table_width + positions,
            values.to(table.dtype.element_ty),
            positions < sequence_length,
        )
    else:
        # Both segments use contiguous DMA/vector transfers within each tile.
        prefix_values = tl.load(
            prefix_data + positions, positions < prefix_length, other=0
        )
        tl.store(
            table + table_row * table_width + positions,
            prefix_values.to(table.dtype.element_ty),
            positions < prefix_length,
        )
        extend_values = tl.load(
            cache_indices + cache_start + positions,
            positions < sequence_length - prefix_length,
            other=0,
        )
        tl.store(
            table + table_row * table_width + prefix_length + positions,
            extend_values.to(table.dtype.element_ty),
            positions < sequence_length - prefix_length,
        )


@dialect(
    name="cuda",
    file=Path(__file__).with_suffix(".hip"),
    extern_func_name="WriteI32",
)
def _write_i32(*args): ...


@dialect(
    name="cuda",
    file=Path(__file__).with_suffix(".hip"),
    extern_func_name="WriteI64",
)
def _write_i64(*args): ...


@libentry()
@triton.jit
def _write_raw(
    table,
    request_rows,
    prefix_pointers,
    prefix_lengths,
    sequence_lengths,
    extend_lengths,
    cache_indices,
    table_width,
    BLOCK_SIZE: tl.constexpr,
    UNIFORM_EXTEND: tl.constexpr,
    OUTPUT_INT64: tl.constexpr,
):
    if OUTPUT_INT64:
        tle_raw.call(
            _write_i64,
            [
                table,
                request_rows,
                prefix_pointers,
                prefix_lengths,
                sequence_lengths,
                extend_lengths,
                cache_indices,
                table_width,
                BLOCK_SIZE,
                UNIFORM_EXTEND,
            ],
        )
    else:
        tle_raw.call(
            _write_i32,
            [
                table,
                request_rows,
                prefix_pointers,
                prefix_lengths,
                sequence_lengths,
                extend_lengths,
                cache_indices,
                table_width,
                BLOCK_SIZE,
                UNIFORM_EXTEND,
            ],
        )


@libentry()
@triton.jit
def _write_request_groups(
    table,
    request_rows,
    prefix_pointers,
    prefix_lengths,
    sequence_lengths,
    extend_lengths,
    cache_indices,
    table_width,
    batch_size,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
    UNIFORM_EXTEND: tl.constexpr,
    HAS_PREFIX: tl.constexpr = True,
    NP2_BATCH: tl.constexpr = 1,
):
    requests = tl.program_id(0) * BLOCK_REQUESTS + tl.arange(0, BLOCK_REQUESTS)
    valid_requests = requests < batch_size
    table_rows = tl.load(request_rows + requests, valid_requests, other=0)
    sequence_length = tl.load(
        sequence_lengths + requests, valid_requests, other=0
    )
    if HAS_PREFIX:
        prefix_length = tl.load(
            prefix_lengths + requests, valid_requests, other=0
        )
        prefix_address = tl.load(
            prefix_pointers + requests, valid_requests, other=0
        ).to(tl.pointer_type(tl.int64))
    if UNIFORM_EXTEND >= 0:
        cache_start = requests.to(tl.int64) * UNIFORM_EXTEND
    else:
        all_requests = tl.arange(0, NP2_BATCH)
        all_extend_lengths = tl.load(
            extend_lengths + all_requests, all_requests < batch_size, other=0
        )
        offsets = tl.cumsum(all_extend_lengths, 0) - all_extend_lengths
        cache_start = tl.gather(
            offsets, tl.minimum(requests, batch_size - 1), 0
        )
    positions = tl.arange(0, BLOCK_TOKENS)
    if not HAS_PREFIX:
        values = tl.load(
            cache_indices + cache_start[:, None] + positions[None, :],
            valid_requests[:, None]
            & (positions[None, :] < sequence_length[:, None]),
            other=0,
        ).to(table.dtype.element_ty)
    else:
        prefix_values = tl.load(
            prefix_address[:, None] + positions[None, :],
            valid_requests[:, None]
            & (positions[None, :] < prefix_length[:, None]),
            other=0,
        )
        extend_values = tl.load(
            cache_indices
            + cache_start[:, None]
            + (positions[None, :] - prefix_length[:, None]),
            valid_requests[:, None]
            & (positions[None, :] >= prefix_length[:, None])
            & (positions[None, :] < sequence_length[:, None]),
            other=0,
        )
        values = tl.where(
            positions[None, :] < prefix_length[:, None],
            prefix_values,
            extend_values,
        ).to(table.dtype.element_ty)
    tl.store(
        table
        + table_rows.to(tl.int64)[:, None] * table_width
        + positions[None, :],
        values,
        valid_requests[:, None]
        & (positions[None, :] < sequence_length[:, None]),
    )


def _get_version():
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


def _summarize_lengths(cpu_tensor: torch.Tensor) -> tuple[int, int]:
    count = cpu_tensor.numel()
    if count == 0:
        return 0, 0
    if count <= 64:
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
    _, max_prefix = _summarize_lengths(prefix_lens_cpu)
    if max_prefix == 0:
        prefix_pointers = req_pool_indices_tensor
    else:
        prefix_pointers = torch.tensor(
            [tensor.data_ptr() for tensor in prefix_tensors],
            device=req_to_token_pool.device,
            dtype=torch.uint64,
        )
    min_extend, max_extend = _summarize_lengths(extend_lens_cpu)
    if max_prefix == 0:
        max_sequence = max_extend
    elif max_extend == 0:
        max_sequence = max_prefix
    elif (
        max_prefix + max_extend <= 1024
        or max_prefix > 1024
        or max_extend > 1024
    ):
        max_sequence = max_prefix + max_extend
    else:
        _, max_sequence = _summarize_lengths(seq_lens_cpu)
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
        max_prefix,
        max_sequence,
        min_extend,
        max_extend,
        prefix_lens_cpu,
        seq_lens_cpu,
        extend_lens_cpu,
    )


def _launch_with_bounds(
    kernel_args,
    batch_size,
    maximum_prefix,
    maximum_sequence,
    min_extend,
    max_extend,
    prefix_lens_cpu,
    seq_lens_cpu,
    extend_lens_cpu,
):
    version = _get_version()
    uniform_extend = max_extend if min_extend == max_extend else -1
    has_prefix = maximum_prefix > 0
    if maximum_sequence == 0:
        _golden_launch(
            kernel_args, prefix_lens_cpu, seq_lens_cpu, extend_lens_cpu
        )
        return
    if batch_size == 1 and maximum_sequence <= 512 and uniform_extend == 0:
        _golden_launch(
            kernel_args, prefix_lens_cpu, seq_lens_cpu, extend_lens_cpu
        )
        return
    np2_batch = triton.next_power_of_2(batch_size)
    if batch_size >= 128 and maximum_sequence <= 4 and uniform_extend >= 0:
        request_tile = 16 if batch_size >= 512 else 4
        _write_request_groups[
            ((batch_size + request_tile - 1) // request_tile,)
        ](
            *kernel_args,
            batch_size,
            1 << (maximum_sequence - 1).bit_length(),
            request_tile,
            uniform_extend,
            has_prefix,
            np2_batch,
            num_warps=4,
        )
        return
    block_size = 128 if maximum_sequence <= 1024 else 512
    if (
        version != "v0"
        and has_prefix
        and 32 <= batch_size < 128
        and maximum_sequence <= 4
        and uniform_extend >= 0
        and kernel_args[0].dtype == torch.int32
    ):
        _write_raw[
            (batch_size, (maximum_sequence + block_size - 1) // block_size)
        ](
            *kernel_args,
            block_size,
            uniform_extend,
            False,
            num_warps=4,
        )
        return
    _write_tiles[
        (batch_size, (maximum_sequence + block_size - 1) // block_size)
    ](
        *kernel_args,
        batch_size,
        block_size,
        uniform_extend,
        True,
        # Nonuniform large batches benefit from a narrower prefix-sum reduction.
        batch_size >= 32
        and uniform_extend < 0
        and kernel_args[0].numel() < 2**31
        and kernel_args[6].numel() < 2**31,
        has_prefix,
        np2_batch,
        num_warps=4,
    )


def _launch_prepared(
    kernel_args, prefix_lens_cpu, seq_lens_cpu, extend_lens_cpu
):
    batch_size = kernel_args[1].numel()
    if batch_size == 0:
        return
    _, maximum_prefix = _summarize_lengths(prefix_lens_cpu)
    _, maximum_sequence = _summarize_lengths(seq_lens_cpu)
    min_extend, max_extend = _summarize_lengths(extend_lens_cpu)
    _launch_with_bounds(
        kernel_args,
        batch_size,
        maximum_prefix,
        maximum_sequence,
        min_extend,
        max_extend,
        prefix_lens_cpu,
        seq_lens_cpu,
        extend_lens_cpu,
    )


__all__ = ["write_cache_indices"]

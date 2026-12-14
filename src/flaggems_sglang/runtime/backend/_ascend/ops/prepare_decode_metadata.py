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

"""Ascend decode metadata with versioned conventional, TLE DSA and compiler paths."""

import logging
import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _token_slots_to_page_ids(token_slots, PAGE_SIZE: tl.constexpr):
    if (PAGE_SIZE & (PAGE_SIZE - 1)) == 0:
        for shift in tl.static_range(0, 31):
            if PAGE_SIZE == (1 << shift):
                result = token_slots >> shift
    else:
        # Integer long division keeps token IDs exact on Ascend as well.
        result = tl.full(token_slots.shape, 0, tl.int32)
        remainder = token_slots
        for shift in tl.static_range(30, -1, -1):
            if PAGE_SIZE <= (2147483647 >> shift):
                subtract_divisor = remainder >= (PAGE_SIZE << shift)
                remainder = tl.where(
                    subtract_divisor,
                    remainder - (PAGE_SIZE << shift),
                    remainder,
                )
                result = result + tl.where(subtract_divisor, 1 << shift, 0)
    return result


@triton.jit
def _write_lengths(
    seq_lens_ptr,
    cache_lens_ptr,
    cu_lens_ptr,
    nsa_lens_ptr,
    nsa_cu_lens_ptr,
    expanded_lens_ptr,
    batch_size,
    KPOOL: tl.constexpr,
    NSA_TOPK: tl.constexpr,
    LENGTH_BLOCK_SIZE: tl.constexpr,
    CHUNK_COLS: tl.constexpr = 0,
    USE_TLE: tl.constexpr = False,
):
    request_offsets = tl.arange(0, LENGTH_BLOCK_SIZE)
    if USE_TLE:
        seq_buffer = tle.dsa.alloc(
            [LENGTH_BLOCK_SIZE],
            seq_lens_ptr.dtype.element_ty,
            tle.dsa.ascend.UB,
        )
        tle.dsa.copy(seq_lens_ptr + request_offsets, seq_buffer, [batch_size])
        sequence_lengths = tl.where(
            request_offsets < batch_size, tle.dsa.to_tensor(seq_buffer), 0
        ).to(tl.int32)
    else:
        sequence_lengths = tl.load(
            seq_lens_ptr + request_offsets,
            request_offsets < batch_size,
            other=0,
        ).to(tl.int32)
    history_lengths = sequence_lengths // KPOOL * KPOOL
    nsa_lengths = (
        tl.minimum(history_lengths, NSA_TOPK)
        + sequence_lengths
        - history_lengths
        if KPOOL > 1
        else tl.minimum(sequence_lengths, NSA_TOPK)
    )
    tl.store(
        cache_lens_ptr + request_offsets,
        sequence_lengths,
        request_offsets < batch_size,
    )
    tl.store(
        expanded_lens_ptr + request_offsets,
        sequence_lengths,
        request_offsets < batch_size,
    )
    tl.store(
        nsa_lens_ptr + request_offsets,
        nsa_lengths,
        request_offsets < batch_size,
    )
    tl.store(cu_lens_ptr, 0)
    tl.store(nsa_cu_lens_ptr, 0)
    if CHUNK_COLS > 0 and LENGTH_BLOCK_SIZE > CHUNK_COLS:
        # Factor long 1D prefix sums into short row chunks to avoid scalar tails.
        num_chunks: tl.constexpr = LENGTH_BLOCK_SIZE // CHUNK_COLS
        seq_matrix = tl.reshape(sequence_lengths, (num_chunks, CHUNK_COLS))
        seq_chunk_sums = tl.sum(seq_matrix, axis=1)
        seq_chunk_prefix = tl.cumsum(seq_chunk_sums, axis=0) - seq_chunk_sums
        cu_values = tl.reshape(
            tl.cumsum(seq_matrix, axis=1) + seq_chunk_prefix[:, None],
            (LENGTH_BLOCK_SIZE,),
        )
        nsa_matrix = tl.reshape(nsa_lengths, (num_chunks, CHUNK_COLS))
        nsa_chunk_sums = tl.sum(nsa_matrix, axis=1)
        nsa_chunk_prefix = tl.cumsum(nsa_chunk_sums, axis=0) - nsa_chunk_sums
        nsa_cu_values = tl.reshape(
            tl.cumsum(nsa_matrix, axis=1) + nsa_chunk_prefix[:, None],
            (LENGTH_BLOCK_SIZE,),
        )
    else:
        cu_values = tl.cumsum(sequence_lengths)
        nsa_cu_values = tl.cumsum(nsa_lengths)
    tl.store(
        cu_lens_ptr + request_offsets + 1,
        cu_values,
        request_offsets < batch_size,
    )
    tl.store(
        nsa_cu_lens_ptr + request_offsets + 1,
        nsa_cu_values,
        request_offsets < batch_size,
    )


@triton.jit
def _process_row_tile(
    req_to_token_ptr,
    page_table_ptr,
    real_page_table_ptr,
    request_stride,
    page_stride,
    real_page_stride,
    page_width,
    real_page_width,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    row_offset,
    request_index,
    sequence_length,
    tile_index,
    HAS_REAL_TABLE: tl.constexpr = False,
    REAL_STRIDE_ALIGNED: tl.constexpr = False,
    HAS_EXTRA_REAL_COLS: tl.constexpr = False,
    ZERO_TILE_SKIP: tl.constexpr = False,
    USE_TLE: tl.constexpr = False,
):
    tile_start = tile_index * BLOCK_SIZE
    column_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
    if ZERO_TILE_SKIP and tile_start >= sequence_length:
        token_slots = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    elif USE_TLE and BLOCK_SIZE <= 16384:
        valid_elems = tl.minimum(
            tl.maximum(
                tl.minimum(page_width, sequence_length) - tile_start, 0
            ),
            BLOCK_SIZE,
        )
        if valid_elems > 0:
            slot_buffer = tle.dsa.alloc(
                [BLOCK_SIZE], tl.int32, tle.dsa.ascend.UB
            )
            tle.dsa.copy(
                req_to_token_ptr
                + request_index * request_stride
                + column_offsets,
                slot_buffer,
                [valid_elems],
            )
            token_slots = tl.where(
                column_offsets < tl.minimum(page_width, sequence_length),
                tle.dsa.to_tensor(slot_buffer),
                0,
            )
        else:
            token_slots = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    else:
        token_slots = tl.load(
            req_to_token_ptr + request_index * request_stride + column_offsets,
            (column_offsets < page_width) & (column_offsets < sequence_length),
            other=0,
        )
    tl.store(
        page_table_ptr + row_offset * page_stride + column_offsets,
        token_slots,
        column_offsets < page_width,
    )
    if HAS_REAL_TABLE:
        if not REAL_STRIDE_ALIGNED:
            if tile_start < real_page_width:
                if ZERO_TILE_SKIP and tile_start >= sequence_length:
                    real_page_ids = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
                else:
                    source_columns = column_offsets * PAGE_SIZE
                    real_page_values = tl.load(
                        req_to_token_ptr
                        + request_index * request_stride
                        + source_columns,
                        (column_offsets < real_page_width)
                        & (source_columns < page_width)
                        & (source_columns < sequence_length),
                        other=0,
                    )
                    real_page_ids = _token_slots_to_page_ids(
                        real_page_values, PAGE_SIZE
                    )
                tl.store(
                    real_page_table_ptr
                    + row_offset * real_page_stride
                    + column_offsets,
                    real_page_ids,
                    column_offsets < real_page_width,
                )
        elif PAGE_SIZE <= BLOCK_SIZE and (PAGE_SIZE & (PAGE_SIZE - 1)) == 0:
            page_offsets = tl.arange(0, BLOCK_SIZE // PAGE_SIZE)
            real_page_columns = (
                tile_index * (BLOCK_SIZE // PAGE_SIZE) + page_offsets
            )
            if ZERO_TILE_SKIP and tile_start >= sequence_length:
                real_page_ids = tl.zeros(
                    (BLOCK_SIZE // PAGE_SIZE,), dtype=tl.int32
                )
            else:
                real_page_values = tl.gather(
                    token_slots.to(tl.float32, bitcast=True),
                    page_offsets * PAGE_SIZE,
                    0,
                ).to(tl.int32, bitcast=True)
                real_page_ids = _token_slots_to_page_ids(
                    real_page_values, PAGE_SIZE
                )
            tl.store(
                real_page_table_ptr
                + row_offset * real_page_stride
                + real_page_columns,
                real_page_ids,
                real_page_columns < tl.cdiv(page_width, PAGE_SIZE),
            )
        else:
            tl.store(
                real_page_table_ptr
                + row_offset * real_page_stride
                + column_offsets // PAGE_SIZE,
                _token_slots_to_page_ids(token_slots, PAGE_SIZE),
                (column_offsets < page_width)
                & (column_offsets % PAGE_SIZE == 0),
            )
        if REAL_STRIDE_ALIGNED and HAS_EXTRA_REAL_COLS:
            tl.store(
                real_page_table_ptr
                + row_offset * real_page_stride
                + column_offsets,
                0,
                (column_offsets >= tl.cdiv(page_width, PAGE_SIZE))
                & (column_offsets < real_page_width),
            )


@triton.jit
def _prepare_decode_metadata_kernel(
    req_to_token_ptr,
    req_indices_ptr,
    seq_lens_ptr,
    cache_lens_ptr,
    cu_lens_ptr,
    nsa_lens_ptr,
    nsa_cu_lens_ptr,
    expanded_lens_ptr,
    page_table_ptr,
    real_page_table_ptr,
    request_stride,
    page_stride,
    real_page_stride,
    batch_size,
    page_width,
    real_page_width,
    NSA_TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LENGTH_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_REAL_TABLE: tl.constexpr = False,
    REAL_STRIDE_ALIGNED: tl.constexpr = False,
    HAS_EXTRA_REAL_COLS: tl.constexpr = False,
    ZERO_TILE_SKIP: tl.constexpr = False,
    USE_TLE: tl.constexpr = False,
):
    program_id = tl.program_id(0)
    if program_id == 0:
        _write_lengths(
            seq_lens_ptr,
            cache_lens_ptr,
            cu_lens_ptr,
            nsa_lens_ptr,
            nsa_cu_lens_ptr,
            expanded_lens_ptr,
            batch_size,
            KPOOL,
            NSA_TOPK,
            LENGTH_BLOCK_SIZE,
            0,
            USE_TLE,
        )
    else:
        tiles_per_row = tl.cdiv(
            tl.maximum(page_width, real_page_width), BLOCK_SIZE
        )
        row_index = (program_id - 1) // tiles_per_row
        tile_index = (program_id - 1) % tiles_per_row
        request_index = tl.load(req_indices_ptr + row_index).to(tl.int64)
        sequence_length = tl.load(seq_lens_ptr + row_index)
        _process_row_tile(
            req_to_token_ptr,
            page_table_ptr,
            real_page_table_ptr,
            request_stride,
            page_stride,
            real_page_stride,
            page_width,
            real_page_width,
            PAGE_SIZE,
            BLOCK_SIZE,
            row_index.to(tl.int64),
            request_index,
            sequence_length,
            tile_index,
            HAS_REAL_TABLE,
            REAL_STRIDE_ALIGNED,
            HAS_EXTRA_REAL_COLS,
            ZERO_TILE_SKIP,
            USE_TLE,
        )


def _get_version():
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


def _launch_metadata_kernel(
    kernel,
    block_cap,
    launch_options,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    cache_lens: torch.Tensor,
    cu_lens: torch.Tensor,
    nsa_lens: torch.Tensor,
    nsa_cu_lens: torch.Tensor,
    expanded_lens: torch.Tensor,
    page_table: torch.Tensor,
    real_page_table: torch.Tensor | None,
    nsa_topk: int,
    kpool: int,
    page_size: int,
    row_loop: bool = False,
) -> None:
    batch_size = req_indices.numel()
    if batch_size == 0:
        return
    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        raise ValueError(
            "req_to_token must be a matrix with contiguous columns"
        )
    if req_to_token.dtype != torch.int32:
        raise ValueError("req_to_token must have dtype int32")
    if req_indices.ndim != 1 or not req_indices.is_contiguous():
        raise ValueError("req_indices must be a contiguous vector")
    if req_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("req_indices must have dtype int32 or int64")
    if (
        seq_lens.ndim != 1
        or not seq_lens.is_contiguous()
        or seq_lens.numel() < batch_size
    ):
        raise ValueError(
            "seq_lens must be a contiguous vector with at least bs entries"
        )
    if seq_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("seq_lens must have dtype int32 or int64")
    if page_size < 1 or kpool < 1 or nsa_topk < 1:
        raise ValueError("page_size, kpool and nsa_topk must be positive")
    small_outputs = (cache_lens, cu_lens, nsa_lens, nsa_cu_lens, expanded_lens)
    for output, size in zip(
        small_outputs,
        (batch_size, batch_size + 1, batch_size, batch_size + 1, batch_size),
    ):
        if (
            output.ndim != 1
            or not output.is_contiguous()
            or output.numel() < size
        ):
            raise ValueError(
                "length outputs must be contiguous vectors of sufficient size"
            )
    tables = (
        (page_table,)
        if real_page_table is None
        else (page_table, real_page_table)
    )
    for table in tables:
        if (
            table.ndim != 2
            or table.stride(1) != 1
            or table.shape[0] < batch_size
        ):
            raise ValueError(
                "page tables must have contiguous columns and at least bs rows"
            )
    outputs = (*small_outputs, *tables)
    if any(output.dtype != torch.int32 for output in outputs):
        raise ValueError("metadata outputs must have dtype int32")
    tensors = (req_to_token, req_indices, seq_lens, *outputs)
    if req_to_token.device.type not in ("cuda", "npu") or any(
        tensor.device != req_to_token.device for tensor in tensors
    ):
        raise ValueError(
            "all metadata tensors must share a CUDA/ROCm/NPU device"
        )
    width = page_table.shape[1]
    if width < 1 or width > req_to_token.shape[1]:
        raise ValueError("page-table width must fit in req_to_token")
    if real_page_table is not None and real_page_table.shape[1] < triton.cdiv(
        width, page_size
    ):
        raise ValueError("real_page_table is too narrow")
    real_page_values = (
        page_table if real_page_table is None else real_page_table
    )
    real_cols = real_page_values.shape[1] if real_page_table is not None else 0
    block_size = min(triton.next_power_of_2(max(width, real_cols)), block_cap)
    row_groups = triton.cdiv(
        batch_size, launch_options.get("ROWS_PER_BLOCK", 1)
    )
    grid_blocks = (
        1 + batch_size
        if row_loop
        else 1 + row_groups * triton.cdiv(max(width, real_cols), block_size)
    )
    kernel[(grid_blocks,)](
        req_to_token,
        req_indices,
        seq_lens,
        cache_lens,
        cu_lens,
        nsa_lens,
        nsa_cu_lens,
        expanded_lens,
        page_table,
        real_page_values,
        req_to_token.stride(0),
        page_table.stride(0),
        real_page_values.stride(0),
        batch_size,
        width,
        real_cols,
        nsa_topk,
        kpool,
        page_size,
        triton.next_power_of_2(batch_size),
        block_size,
        **launch_options,
    )


logger = logging.getLogger(__name__)


@triton.jit
def _prepare_grouped_metadata_kernel(
    req_to_token_ptr,
    req_indices_ptr,
    seq_lens_ptr,
    cache_lens_ptr,
    cu_lens_ptr,
    nsa_lens_ptr,
    nsa_cu_lens_ptr,
    expanded_lens_ptr,
    page_table_ptr,
    real_page_table_ptr,
    request_stride,
    page_stride,
    real_page_stride,
    batch_size,
    page_width,
    real_page_width,
    NSA_TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LENGTH_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    program_id = tl.program_id(0)
    if program_id == 0:
        _write_lengths(
            seq_lens_ptr,
            cache_lens_ptr,
            cu_lens_ptr,
            nsa_lens_ptr,
            nsa_cu_lens_ptr,
            expanded_lens_ptr,
            batch_size,
            KPOOL,
            NSA_TOPK,
            LENGTH_BLOCK_SIZE,
        )
    else:
        tiles_per_row = tl.cdiv(
            tl.maximum(page_width, real_page_width), BLOCK_SIZE
        )
        row_index = (
            program_id - 1
        ) // tiles_per_row * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
        column_offsets = (
            program_id - 1
        ) % tiles_per_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        request_index = tl.load(
            req_indices_ptr + row_index, row_index < batch_size, other=0
        ).to(tl.int64)
        sequence_length = tl.load(
            seq_lens_ptr + row_index, row_index < batch_size, other=0
        )
        valid = (row_index[:, None] < batch_size) & (
            column_offsets[None, :] < page_width
        )
        token_slots = tl.load(
            req_to_token_ptr
            + request_index[:, None] * request_stride
            + column_offsets[None, :],
            valid & (column_offsets[None, :] < sequence_length[:, None]),
            other=0,
        )
        tl.store(
            page_table_ptr
            + row_index[:, None].to(tl.int64) * page_stride
            + column_offsets[None, :],
            token_slots,
            valid,
        )


@triton.jit
def _prepare_multi_row_metadata_kernel(
    req_to_token_ptr,
    req_indices_ptr,
    seq_lens_ptr,
    cache_lens_ptr,
    cu_lens_ptr,
    nsa_lens_ptr,
    nsa_cu_lens_ptr,
    expanded_lens_ptr,
    page_table_ptr,
    real_page_table_ptr,
    request_stride,
    page_stride,
    real_page_stride,
    batch_size,
    page_width,
    real_page_width,
    NSA_TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LENGTH_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    HAS_REAL_TABLE: tl.constexpr = False,
    REAL_STRIDE_ALIGNED: tl.constexpr = False,
    HAS_EXTRA_REAL_COLS: tl.constexpr = False,
    ZERO_TILE_SKIP: tl.constexpr = True,
    CHUNK_COLS: tl.constexpr = 0,
    USE_TLE: tl.constexpr = False,
):
    program_id = tl.program_id(0)
    if program_id == 0:
        _write_lengths(
            seq_lens_ptr,
            cache_lens_ptr,
            cu_lens_ptr,
            nsa_lens_ptr,
            nsa_cu_lens_ptr,
            expanded_lens_ptr,
            batch_size,
            KPOOL,
            NSA_TOPK,
            LENGTH_BLOCK_SIZE,
            CHUNK_COLS,
            USE_TLE,
        )
    else:
        tiles_per_row = tl.cdiv(
            tl.maximum(page_width, real_page_width), BLOCK_SIZE
        )
        row_group = (program_id - 1) // tiles_per_row
        tile_index = (program_id - 1) % tiles_per_row
        for group_offset in range(ROWS_PER_BLOCK):
            row_index = row_group * ROWS_PER_BLOCK + group_offset
            if row_index < batch_size:
                request_index = tl.load(req_indices_ptr + row_index).to(
                    tl.int64
                )
                sequence_length = tl.load(seq_lens_ptr + row_index)
                _process_row_tile(
                    req_to_token_ptr,
                    page_table_ptr,
                    real_page_table_ptr,
                    request_stride,
                    page_stride,
                    real_page_stride,
                    page_width,
                    real_page_width,
                    PAGE_SIZE,
                    BLOCK_SIZE,
                    row_index.to(tl.int64),
                    request_index,
                    sequence_length,
                    tile_index,
                    HAS_REAL_TABLE,
                    REAL_STRIDE_ALIGNED,
                    HAS_EXTRA_REAL_COLS,
                    ZERO_TILE_SKIP,
                    USE_TLE,
                )


@triton.jit
def _prepare_row_loop_metadata_kernel(
    req_to_token_ptr,
    req_indices_ptr,
    seq_lens_ptr,
    cache_lens_ptr,
    cu_lens_ptr,
    nsa_lens_ptr,
    nsa_cu_lens_ptr,
    expanded_lens_ptr,
    page_table_ptr,
    real_page_table_ptr,
    request_stride,
    page_stride,
    real_page_stride,
    batch_size,
    page_width,
    real_page_width,
    NSA_TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LENGTH_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_REAL_TABLE: tl.constexpr = False,
    REAL_STRIDE_ALIGNED: tl.constexpr = False,
    HAS_EXTRA_REAL_COLS: tl.constexpr = False,
    ZERO_TILE_SKIP: tl.constexpr = True,
    USE_TLE: tl.constexpr = False,
):
    program_id = tl.program_id(0)
    if program_id == 0:
        _write_lengths(
            seq_lens_ptr,
            cache_lens_ptr,
            cu_lens_ptr,
            nsa_lens_ptr,
            nsa_cu_lens_ptr,
            expanded_lens_ptr,
            batch_size,
            KPOOL,
            NSA_TOPK,
            LENGTH_BLOCK_SIZE,
            0,
            USE_TLE,
        )
    else:
        row_index = program_id - 1
        row_offset = row_index.to(tl.int64)
        request_index = tl.load(req_indices_ptr + row_index).to(tl.int64)
        sequence_length = tl.load(seq_lens_ptr + row_index)
        tiles_per_row = tl.cdiv(
            tl.maximum(page_width, real_page_width), BLOCK_SIZE
        )
        for tile_index in range(tiles_per_row):
            _process_row_tile(
                req_to_token_ptr,
                page_table_ptr,
                real_page_table_ptr,
                request_stride,
                page_stride,
                real_page_stride,
                page_width,
                real_page_width,
                PAGE_SIZE,
                BLOCK_SIZE,
                row_offset,
                request_index,
                sequence_length,
                tile_index,
                HAS_REAL_TABLE,
                REAL_STRIDE_ALIGNED,
                HAS_EXTRA_REAL_COLS,
                ZERO_TILE_SKIP,
                USE_TLE,
            )


def prepare_decode_metadata(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    cache_lens: torch.Tensor,
    cu_lens: torch.Tensor,
    nsa_lens: torch.Tensor,
    nsa_cu_lens: torch.Tensor,
    expanded_lens: torch.Tensor,
    page_table: torch.Tensor,
    real_page_table: torch.Tensor | None,
    nsa_topk: int,
    kpool: int,
    page_size: int,
) -> None:
    """Fill persistent NSA lengths, prefix sums and page tables in place."""
    logger.debug("GEMS PREPARE_DECODE_METADATA ASCEND")
    version = _get_version()
    batch_size = req_indices.numel()
    width = page_table.size(1) if page_table.ndim == 2 else 0
    has_real_table = real_page_table is not None
    real_cols = real_page_table.shape[1] if has_real_table else 0
    real_aligned = (
        real_page_table is None or real_page_table.stride(0) % 8 == 0
    )
    page_aligned = (
        req_to_token.ndim == 2
        and page_table.ndim == 2
        and width % 32 == 0
        and req_to_token.stride(0) % 8 == 0
        and page_table.stride(0) % 8 == 0
    )
    launch_options = dict(
        HAS_REAL_TABLE=has_real_table,
        REAL_STRIDE_ALIGNED=real_aligned,
        HAS_EXTRA_REAL_COLS=(
            has_real_table and real_cols > triton.cdiv(width, page_size)
        ),
        USE_TLE=version in ("v1", "v2"),
    )
    row_loop = False
    if (
        version in ("v1", "v2")
        and batch_size >= 128
        and page_aligned
        and real_aligned
        and width >= 65536
    ):
        # One core walks all 8K tiles of a long row sequentially with TLE DSA copy.
        kernel = _prepare_row_loop_metadata_kernel
        block_cap = 8192
        launch_options["ZERO_TILE_SKIP"] = True
        row_loop = True
    elif (
        version in ("v1", "v2")
        and batch_size < 128
        and page_aligned
        and real_aligned
        and width >= 8192
    ):
        kernel = _prepare_decode_metadata_kernel
        block_cap = 32768 if batch_size >= 8 else 16384
    elif (
        version in ("v1", "v2")
        and batch_size >= 64
        and 128 < width <= 4096
        and real_aligned
    ):
        kernel = _prepare_multi_row_metadata_kernel
        block_cap = 4096
        launch_options.update(
            ROWS_PER_BLOCK=8,
            ZERO_TILE_SKIP=True,
            CHUNK_COLS=16 if batch_size > 256 else 0,
        )
    elif version in ("v1", "v2") and batch_size > 256 and 0 < width <= 128:
        kernel = _prepare_multi_row_metadata_kernel
        block_cap = 128
        launch_options.update(
            ROWS_PER_BLOCK=16, ZERO_TILE_SKIP=True, CHUNK_COLS=16
        )
    elif batch_size >= 128 and 0 < width <= 128 and real_page_table is None:
        kernel = _prepare_grouped_metadata_kernel
        block_cap = 128
        launch_options = dict(ROWS_PER_BLOCK=2)
    else:
        kernel = _prepare_decode_metadata_kernel
        block_cap = 4096 if real_aligned else 1024
    _launch_metadata_kernel(
        kernel,
        block_cap,
        launch_options,
        req_to_token,
        req_indices,
        seq_lens,
        cache_lens=cache_lens,
        cu_lens=cu_lens,
        nsa_lens=nsa_lens,
        nsa_cu_lens=nsa_cu_lens,
        expanded_lens=expanded_lens,
        page_table=page_table,
        real_page_table=real_page_table,
        nsa_topk=nsa_topk,
        kpool=kpool,
        page_size=page_size,
        row_loop=row_loop,
    )


__all__ = ["prepare_decode_metadata"]

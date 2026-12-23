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

"""Hygon decode metadata: Triton v0, TLE Raw v1 and compiler-tuned v2."""

import logging
import os
from importlib import import_module, metadata
from pathlib import Path

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version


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
):
    request_offsets = tl.arange(0, LENGTH_BLOCK_SIZE)
    sequence_lengths = tl.load(
        seq_lens_ptr + request_offsets, request_offsets < batch_size, other=0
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
    tl.store(
        cu_lens_ptr + request_offsets + 1,
        tl.cumsum(sequence_lengths),
        request_offsets < batch_size,
    )
    tl.store(
        nsa_cu_lens_ptr + request_offsets + 1,
        tl.cumsum(nsa_lengths),
        request_offsets < batch_size,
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
    FULL_TILE_FAST_PATH: tl.constexpr = False,
    ZERO_TILE_SKIP: tl.constexpr = False,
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
        row_index = (program_id - 1) // tiles_per_row
        row_offset = row_index.to(tl.int64)
        tile_index = (program_id - 1) % tiles_per_row
        request_index = tl.load(req_indices_ptr + row_index).to(tl.int64)
        sequence_length = tl.load(seq_lens_ptr + row_index)
        tile_start = tile_index * BLOCK_SIZE
        column_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
        if (
            FULL_TILE_FAST_PATH
            and tile_start + BLOCK_SIZE <= page_width
            and tile_start + BLOCK_SIZE <= sequence_length
        ):
            token_slots = tl.load(
                req_to_token_ptr
                + request_index * request_stride
                + column_offsets
            )
            tl.store(
                page_table_ptr + row_offset * page_stride + column_offsets,
                token_slots,
            )
        elif ZERO_TILE_SKIP and tile_start >= sequence_length:
            token_slots = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
            tl.store(
                page_table_ptr + row_offset * page_stride + column_offsets,
                token_slots,
                column_offsets < page_width,
            )
        else:
            token_slots = tl.load(
                req_to_token_ptr
                + request_index * request_stride
                + column_offsets,
                (column_offsets < page_width)
                & (column_offsets < sequence_length),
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
            elif (
                PAGE_SIZE <= BLOCK_SIZE and (PAGE_SIZE & (PAGE_SIZE - 1)) == 0
            ):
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


def _get_version():
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v2")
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
    kernel[(1 + row_groups * triton.cdiv(max(width, real_cols), block_size),)](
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
        extern_func_name="Decode32x32",
    )
    def _raw32x32(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="Decode32x64",
    )
    def _raw32x64(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="Decode64x32",
    )
    def _raw64x32(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="Decode64x64",
    )
    def _raw64x64(*args): ...


@triton.jit
def _prepare_decode_metadata_raw_kernel(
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
    INDEX_INT64: tl.constexpr,
    LENGTH_INT64: tl.constexpr,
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
    elif INDEX_INT64:
        if LENGTH_INT64:
            tle_raw.call(
                _raw64x64,
                [
                    req_to_token_ptr,
                    req_indices_ptr,
                    seq_lens_ptr,
                    page_table_ptr,
                    real_page_table_ptr,
                    request_stride,
                    page_stride,
                    real_page_stride,
                    page_width,
                    real_page_width,
                    PAGE_SIZE,
                    BLOCK_SIZE,
                ],
            )
        else:
            tle_raw.call(
                _raw64x32,
                [
                    req_to_token_ptr,
                    req_indices_ptr,
                    seq_lens_ptr,
                    page_table_ptr,
                    real_page_table_ptr,
                    request_stride,
                    page_stride,
                    real_page_stride,
                    page_width,
                    real_page_width,
                    PAGE_SIZE,
                    BLOCK_SIZE,
                ],
            )
    elif LENGTH_INT64:
        tle_raw.call(
            _raw32x64,
            [
                req_to_token_ptr,
                req_indices_ptr,
                seq_lens_ptr,
                page_table_ptr,
                real_page_table_ptr,
                request_stride,
                page_stride,
                real_page_stride,
                page_width,
                real_page_width,
                PAGE_SIZE,
                BLOCK_SIZE,
            ],
        )
    else:
        tle_raw.call(
            _raw32x32,
            [
                req_to_token_ptr,
                req_indices_ptr,
                seq_lens_ptr,
                page_table_ptr,
                real_page_table_ptr,
                request_stride,
                page_stride,
                real_page_stride,
                page_width,
                real_page_width,
                PAGE_SIZE,
                BLOCK_SIZE,
            ],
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
    logger.debug("GEMS PREPARE_DECODE_METADATA HYGON")
    version = _get_version()
    width = page_table.size(1) if page_table.ndim == 2 else 0
    batch = req_indices.numel()
    element_count = batch * width
    vector_aligned = (
        req_to_token.ndim == 2
        and width % 4 == 0
        and req_to_token.stride(0) % 4 == 0
        and page_table.ndim == 2
        and page_table.stride(0) % 4 == 0
        and req_to_token.data_ptr() % 16 == 0
        and page_table.data_ptr() % 16 == 0
        and page_size % 4 == 0
    )
    # Scalar HIP Raw accelerates narrow unaligned rows where vectorized loads do not apply.
    scalar_raw_layout = width < 256 and width % 4 != 0
    use_raw_kernel = (
        version in ("v1", "v2") and _USE_HCU_RAW and scalar_raw_layout
    )

    block_cap = 1024
    launch_options = dict(num_warps=4, num_stages=2)
    if use_raw_kernel:
        launch_options.update(
            INDEX_INT64=req_indices.dtype == torch.int64,
            LENGTH_INT64=seq_lens.dtype == torch.int64,
        )
    else:
        has_real_table = real_page_table is not None
        real_cols = real_page_table.shape[1] if has_real_table else 0
        launch_options.update(
            HAS_REAL_TABLE=has_real_table,
            REAL_STRIDE_ALIGNED=(
                has_real_table and real_page_table.stride(0) % 8 == 0
            ),
            HAS_EXTRA_REAL_COLS=(
                has_real_table and real_cols > triton.cdiv(width, page_size)
            ),
            FULL_TILE_FAST_PATH=True,
            ZERO_TILE_SKIP=True,
            num_warps=(
                1
                if (
                    version == "v2"
                    and vector_aligned
                    and element_count <= 1 << 21
                )
                else 4
            ),
        )
    _launch_metadata_kernel(
        (
            _prepare_decode_metadata_raw_kernel
            if use_raw_kernel
            else _prepare_decode_metadata_kernel
        ),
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
    )


__all__ = ["prepare_decode_metadata"]

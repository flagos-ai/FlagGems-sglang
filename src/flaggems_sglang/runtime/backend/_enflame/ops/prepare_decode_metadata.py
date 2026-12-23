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

"""Prepare NSA replay metadata directly in persistent CUDA-graph buffers.

Initial Triton baseline from SGLang 0.5.18+flagos, srt/layers/attention/nsa/replay_metadata.py.
Sequence lengths and the request table remain GPU-owned.  The kernel derives
the integer lengths, prefix sums, NSA lengths and both page-table layouts
without temporary tensors, host reads or a subsequent metadata copy.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_decode_metadata_kernel(
    ReqToToken,
    ReqIndices,
    SeqLens,
    CacheLens,
    CuLens,
    NsaLens,
    NsaCuLens,
    ExpandedLens,
    PageTable,
    RealPageTable,
    req_stride,
    page_stride,
    real_stride,
    num_reqs,
    page_cols,
    real_cols,
    NSA_TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_REAL_TABLE: tl.constexpr,
    LENS_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    REAL_BLOCK: tl.constexpr,
    GRID: tl.constexpr,
    INLINE_REAL: tl.constexpr,
):
    pid = tl.program_id(0)

    # This block owns all small metadata.  It reads only the input sequence
    # lengths, so it has no dependency on any other block in this launch.
    if pid == 0:
        request_offsets = tl.arange(0, LENS_BLOCK)
        sequence_lengths = tl.load(
            SeqLens + request_offsets, request_offsets < num_reqs, other=0
        ).to(tl.int32)
        if KPOOL > 1:
            history = (sequence_lengths // KPOOL) * KPOOL
            nsa_lengths = (
                tl.minimum(history, NSA_TOPK) + sequence_lengths - history
            )
        else:
            nsa_lengths = tl.minimum(sequence_lengths, NSA_TOPK)
        tl.store(
            CacheLens + request_offsets,
            sequence_lengths,
            request_offsets < num_reqs,
        )
        tl.store(
            ExpandedLens + request_offsets,
            sequence_lengths,
            request_offsets < num_reqs,
        )
        tl.store(
            NsaLens + request_offsets, nsa_lengths, request_offsets < num_reqs
        )
        tl.store(CuLens, 0)
        tl.store(NsaCuLens, 0)
        tl.store(
            CuLens + request_offsets + 1,
            tl.cumsum(sequence_lengths),
            request_offsets < num_reqs,
        )
        tl.store(
            NsaCuLens + request_offsets + 1,
            tl.cumsum(nsa_lengths),
            request_offsets < num_reqs,
        )

    if pid > 0:
        worker_pid = pid - 1
        worker_count = GRID - 1
        page_tiles_per_row = (page_cols + BLOCK - 1) // BLOCK
        total_page_tiles = num_reqs * page_tiles_per_row
        tiles_per_prog = (total_page_tiles + worker_count - 1) // worker_count
        tile = worker_pid * tiles_per_prog
        tile_end = tl.minimum(tile + tiles_per_prog, total_page_tiles)
        row = tl.minimum(tile // page_tiles_per_row, num_reqs - 1)
        col_tile = tile - row * page_tiles_per_row
        request_index = tl.load(ReqIndices + row).to(tl.int64)
        seq_len = tl.load(SeqLens + row)
        while tile < tile_end:
            cols = col_tile * BLOCK + tl.arange(0, BLOCK)
            mask = cols < page_cols
            src_row = ReqToToken + request_index * req_stride
            dst_row = PageTable + row.to(tl.int64) * page_stride
            token_slots = tl.load(
                src_row + cols, mask & (cols < seq_len), other=0
            )
            tl.store(dst_row + cols, token_slots, mask)
            if INLINE_REAL:
                real_cols_vec = col_tile * REAL_BLOCK + tl.arange(
                    0, REAL_BLOCK
                )
                real_mask = real_cols_vec < real_cols
                source_cols = real_cols_vec * PAGE_SIZE
                sampled = tl.load(
                    src_row + source_cols,
                    real_mask
                    & (source_cols < page_cols)
                    & (source_cols < seq_len),
                    other=0,
                )
                real_dst_row = RealPageTable + row.to(tl.int64) * real_stride
                tl.store(
                    real_dst_row + real_cols_vec,
                    sampled // PAGE_SIZE,
                    real_mask,
                )
            tile += 1
            col_tile += 1
            if col_tile == page_tiles_per_row:
                col_tile = 0
                row += 1
                if tile < tile_end:
                    request_index = tl.load(ReqIndices + row).to(tl.int64)
                    seq_len = tl.load(SeqLens + row)

        if HAS_REAL_TABLE and not INLINE_REAL:
            real_tiles_per_row = (real_cols + REAL_BLOCK - 1) // REAL_BLOCK
            total_real_tiles = num_reqs * real_tiles_per_row
            real_per_prog = (
                total_real_tiles + worker_count - 1
            ) // worker_count
            rtile = worker_pid * real_per_prog
            rtile_end = tl.minimum(rtile + real_per_prog, total_real_tiles)
            while rtile < rtile_end:
                rrow = rtile // real_tiles_per_row
                rcol_tile = rtile - rrow * real_tiles_per_row
                request_index = tl.load(ReqIndices + rrow).to(tl.int64)
                seq_len = tl.load(SeqLens + rrow)
                cols = rcol_tile * REAL_BLOCK + tl.arange(0, REAL_BLOCK)
                real_mask = cols < real_cols
                source_cols = cols * PAGE_SIZE
                src_row = ReqToToken + request_index * req_stride
                sampled = tl.load(
                    src_row + source_cols,
                    real_mask
                    & (source_cols < page_cols)
                    & (source_cols < seq_len),
                    other=0,
                )
                dst_row = RealPageTable + rrow.to(tl.int64) * real_stride
                tl.store(dst_row + cols, sampled // PAGE_SIZE, real_mask)
                rtile += 1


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
    """Generate one decode batch's final metadata in one GPU launch.

    ``req_indices`` and ``seq_lens`` describe the padded graph batch.  Callers
    order this launch after the GPU update of sequence lengths and before graph
    replay on the same stream (or with a stream event).  The complete page-table
    width is overwritten, including zeroing rows/tails invalidated by request
    replacement or a shorter sequence.  All destinations keep their addresses.
    """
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
    if req_to_token.device.type not in ("cuda", "npu", "gcu") or any(
        tensor.device != req_to_token.device for tensor in tensors
    ):
        raise ValueError(
            "all metadata tensors must share a CUDA/ROCm/NPU/GCU device"
        )
    width = page_table.shape[1]
    if width < 1 or width > req_to_token.shape[1]:
        raise ValueError("page-table width must fit in req_to_token")
    if real_page_table is not None and real_page_table.shape[1] < triton.cdiv(
        width, page_size
    ):
        raise ValueError("real_page_table is too narrow")
    real = page_table if real_page_table is None else real_page_table
    real_cols = real.shape[1] if real_page_table is not None else 0
    block_size = min(max(triton.next_power_of_2(width), 1024), 32768)
    page_tiles_per_row = triton.cdiv(width, block_size)
    inline_real = (
        real_page_table is not None
        and (page_size & (page_size - 1)) == 0
        and block_size % page_size == 0
        and real_cols <= page_tiles_per_row * (block_size // page_size)
    )
    real_block_size = (
        block_size // page_size
        if inline_real
        else min(max(triton.next_power_of_2(real_cols), 256), 2048)
    )
    grid_size = 48
    page_tiles = batch_size * page_tiles_per_row
    real_tiles = (
        batch_size * triton.cdiv(real_cols, real_block_size)
        if real_page_table is not None and not inline_real
        else 0
    )
    launch_grid = min(grid_size, max(page_tiles, real_tiles, 1) + 1)
    _prepare_decode_metadata_kernel[(launch_grid,)](
        req_to_token,
        req_indices,
        seq_lens,
        cache_lens,
        cu_lens,
        nsa_lens,
        nsa_cu_lens,
        expanded_lens,
        page_table,
        real,
        req_to_token.stride(0),
        page_table.stride(0),
        real.stride(0),
        batch_size,
        width,
        real_cols,
        NSA_TOPK=nsa_topk,
        KPOOL=kpool,
        PAGE_SIZE=page_size,
        HAS_REAL_TABLE=real_page_table is not None,
        LENS_BLOCK=triton.next_power_of_2(batch_size),
        BLOCK=block_size,
        REAL_BLOCK=real_block_size,
        GRID=launch_grid,
        INLINE_REAL=inline_real,
        num_warps=2 if batch_size * width >= 32 * 1024 * 1024 else 1,
    )


__all__ = ["prepare_decode_metadata"]

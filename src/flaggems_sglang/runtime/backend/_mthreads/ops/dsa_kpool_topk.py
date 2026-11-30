# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.dsa_kpool_topk import (
    _GROUP_TOPK,
    _INDEX_BITS,
    _compaction_positions,
    _load_key,
    _local_width,
    _row_window,
    _segment_size,
    _supported,
)

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

__all__ = ["dsa_kpool_topk"] if tle is not None else []


@triton.jit
def _write_selected(
    output, selected, lanes, count, width, PACKED: tl.constexpr
):
    if PACKED:
        sorted_keys = tl.sort(selected, descending=True)
        rank = (sorted_keys & ((1 << _INDEX_BITS) - 1)).to(tl.int32)
        tl.store(output + lanes, tl.where(rank != 0, width - rank, -1))
    else:
        tl.store(output + lanes, selected, lanes < count)


@triton.jit
def _select(
    source,
    output,
    start,
    count,
    width,
    BLOCK: tl.constexpr,
    PACKED: tl.constexpr,
):
    output_lanes = tl.arange(0, _GROUP_TOPK)
    if count <= _GROUP_TOPK:
        _, selected = _load_key(
            source, start + output_lanes, output_lanes < count, width, PACKED
        )
        _write_selected(output, selected, output_lanes, count, width, PACKED)
    else:
        lanes = tl.arange(0, BLOCK)
        bins = tl.arange(0, 256)
        hist = tle.gpu.alloc(
            [256], dtype=tl.int32, layout=None, scope=tle.gpu.smem
        )
        hist_ptr = tle.gpu.local_ptr(hist, (bins,))
        threshold = tl.full((), 0, tl.uint32)
        prefix = tl.full((), 0, tl.uint32)
        remaining = tl.full((), _GROUP_TOPK, tl.int32)
        tiles = tl.cdiv(count, BLOCK)
        for shift in tl.static_range(24, -1, -8):
            tl.store(hist_ptr, tl.full([256], 0, tl.int32))
            tl.debug_barrier()
            for tile in tl.range(tiles):
                offset = tile * BLOCK + lanes
                valid = offset < count
                key, _ = _load_key(
                    source, start + offset, valid, width, PACKED
                )
                digit = ((key >> shift) & 255).to(tl.int32)
                tl.atomic_add(
                    tle.gpu.local_ptr(hist, (digit,)),
                    1,
                    mask=valid & ((key & prefix) == threshold),
                    sem="relaxed",
                    scope="cta",
                )
            tl.debug_barrier()
            counts = tl.load(hist_ptr)
            cumulative = tl.cumsum(counts, 0, reverse=True)
            above = cumulative - counts
            contains = (above < remaining) & (cumulative >= remaining)
            selected_digit = tl.sum(tl.where(contains, bins, 0), 0).to(
                tl.uint32
            )
            threshold |= selected_digit << shift
            prefix |= tl.full((), 255, tl.uint32) << shift
            remaining -= tl.sum(tl.where(contains, above, 0), 0)
            tl.debug_barrier()

        # The merge sorts the compact result directly in the CTA, without a global buffer.
        result = tle.gpu.alloc(
            [_GROUP_TOPK], dtype=tl.int64, layout=None, scope=tle.gpu.smem
        )
        higher_limit = _GROUP_TOPK - remaining
        higher_base = 0
        equal_base = higher_limit
        for tile in tl.range(tiles):
            if higher_base < higher_limit or equal_base < _GROUP_TOPK:
                offset = tile * BLOCK + lanes
                valid = offset < count
                key, packed = _load_key(
                    source, start + offset, valid, width, PACKED
                )
                position, write, higher_count, equal_count = (
                    _compaction_positions(
                        key,
                        valid,
                        threshold,
                        higher_base,
                        equal_base,
                    )
                )
                target = tle.gpu.local_ptr(
                    result, (tl.where(write, position, 0),)
                )
                tl.store(target, packed, write)
                higher_base += higher_count
                equal_base += equal_count
        tl.debug_barrier()
        selected = tl.load(tle.gpu.local_ptr(result, (output_lanes,)))
        _write_selected(output, selected, output_lanes, count, width, PACKED)


@triton.jit
def _segment_topk(
    scores,
    lengths,
    row_starts,
    candidates,
    stride_score,
    stride_length,
    stride_start,
    backing_width,
    width,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    RAGGED: tl.constexpr,
):
    row = tl.program_id(0)
    segment = tl.program_id(1)
    row_start, length = _row_window(
        lengths,
        row_starts,
        row,
        stride_length,
        stride_start,
        backing_width,
        width,
        RAGGED,
    )
    span = _segment_size(length, PARTS)
    start = segment * span
    count = tl.minimum(length - start, span)
    if count > 0:
        source = scores + row.to(tl.int64) * stride_score + row_start
        output = candidates + (row * PARTS + segment) * _GROUP_TOPK
        _select(source, output, start, count, width, BLOCK, False)


@triton.jit
def _merge_topk(
    lengths,
    row_starts,
    candidates,
    output,
    stride_length,
    stride_start,
    backing_width,
    width,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    RAGGED: tl.constexpr,
):
    row = tl.program_id(0)
    _, length = _row_window(
        lengths,
        row_starts,
        row,
        stride_length,
        stride_start,
        backing_width,
        width,
        RAGGED,
    )
    span = _segment_size(length, PARTS)
    preceding = tl.maximum(tl.cdiv(length, span) - 1, 0)
    count = preceding * _GROUP_TOPK + tl.minimum(
        length - preceding * span, _GROUP_TOPK
    )
    source = candidates + row * PARTS * _GROUP_TOPK
    _select(source, output + row * _GROUP_TOPK, 0, count, width, BLOCK, True)


def _dsa_kpool_topk(
    scores,
    lengths,
    *,
    parts,
    segment_block,
    merge_block,
    warps,
    row_starts=None,
    max_group_length=None,
):
    rows, backing_width = scores.shape
    width = _local_width(backing_width, row_starts, max_group_length)
    starts = lengths if row_starts is None else row_starts
    ragged = row_starts is not None
    groups = _GROUP_TOPK.value
    indices = torch.empty(
        (rows, groups), device=scores.device, dtype=torch.int32
    )
    if rows:
        candidates = torch.empty(
            (rows, parts, groups), device=scores.device, dtype=torch.int64
        )
        _segment_topk[(rows, parts)](
            scores,
            lengths,
            starts,
            candidates,
            scores.stride(0),
            lengths.stride(0),
            starts.stride(0),
            backing_width,
            width,
            parts,
            segment_block,
            ragged,
            num_warps=warps,
            num_stages=1,
        )
        _merge_topk[(rows,)](
            lengths,
            starts,
            candidates,
            indices,
            lengths.stride(0),
            starts.stride(0),
            backing_width,
            width,
            parts,
            merge_block,
            ragged,
            num_warps=warps,
            num_stages=1,
        )
    return indices


def dsa_kpool_topk(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    *,
    row_starts: Optional[torch.Tensor] = None,
    max_group_length: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Select window-relative KPool groups using MUSA shared memory."""
    if not _supported(scores, lengths, row_starts, max_group_length):
        return None
    if row_starts is None:
        return _dsa_kpool_topk(
            scores,
            lengths,
            parts=8,
            segment_block=2048,
            merge_block=2048,
            warps=8,
            max_group_length=max_group_length,
        )
    return _dsa_kpool_topk(
        scores,
        lengths,
        parts=4,
        segment_block=1024,
        merge_block=2048,
        warps=4,
        row_starts=row_starts,
        max_group_length=max_group_length,
    )

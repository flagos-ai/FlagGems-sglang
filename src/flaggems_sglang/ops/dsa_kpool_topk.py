# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = ["dsa_kpool_topk"]

_GROUP_TOPK = tl.constexpr(512)
_INDEX_BITS = tl.constexpr(19)
_MAX_GROUPS = 262144


@triton.jit
def _score_key(scores):
    bits = scores.to(tl.uint32, bitcast=True)
    # Both IEEE zero encodings compare equal; the original index breaks ties.
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits).to(tl.uint32)
    flip = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
        tl.uint32
    )
    return tl.where(scores == scores, bits ^ flip, 0xFFFFFFFF).to(tl.uint32)


@triton.jit
def _load_key(source, columns, valid, width, PACKED: tl.constexpr):
    if PACKED:
        packed = tl.load(source + columns, valid, 0)
        key = (packed >> _INDEX_BITS).to(tl.uint32)
    else:
        key = _score_key(tl.load(source + columns, valid, 0.0))
        packed = (key.to(tl.int64) << _INDEX_BITS) | (width - columns).to(
            tl.int64
        )
    return key, tl.where(valid, packed, 0)


@triton.jit
def _compaction_positions(key, valid, threshold, higher_base, equal_base):
    higher = valid & (key > threshold)
    equal = valid & (key == threshold)
    # Both tile counts fit in 16 bits. A single scan computes both prefixes.
    counts = (higher.to(tl.int32) << 16) | equal.to(tl.int32)
    inclusive = tl.cumsum(counts, 0)
    total = tl.sum(counts, 0)
    position = (
        tl.where(
            higher,
            higher_base + (inclusive >> 16),
            equal_base + (inclusive & 65535),
        )
        - 1
    )
    return (
        position,
        (higher | equal) & (position < _GROUP_TOPK),
        total >> 16,
        total & 65535,
    )


@triton.jit
def _select(
    source,
    output,
    start,
    count,
    width,
    BLOCK: tl.constexpr,
    RADIX_BITS: tl.constexpr,
    PACKED: tl.constexpr,
):
    """Write up to K keys, keeping the original order among equal score keys."""
    if count <= _GROUP_TOPK:
        output_lanes = tl.arange(0, _GROUP_TOPK)
        output_valid = output_lanes < count
        output_columns = start + output_lanes
        _, packed_all = _load_key(
            source, output_columns, output_valid, width, PACKED
        )
        tl.store(output + output_lanes, packed_all)
    else:
        lanes = tl.arange(0, BLOCK)
        bins = tl.arange(0, 1 << RADIX_BITS)
        digit_mask: tl.constexpr = (1 << RADIX_BITS) - 1
        threshold = tl.full((), 0, tl.uint32)
        prefix = tl.full((), 0, tl.uint32)
        remaining = tl.full((), _GROUP_TOPK, tl.int32)
        tiles = tl.cdiv(count, BLOCK)
        for shift in tl.static_range(32 - RADIX_BITS, -1, -RADIX_BITS):
            counts = tl.full([1 << RADIX_BITS], 0, tl.int32)
            for tile in tl.range(tiles):
                offset = tile * BLOCK + lanes
                valid = offset < count
                key, _ = _load_key(
                    source, start + offset, valid, width, PACKED
                )
                digit = ((key >> shift) & digit_mask).to(tl.int32)
                counts += tl.histogram(
                    digit,
                    1 << RADIX_BITS,
                    valid & ((key & prefix) == threshold),
                )
            cumulative = tl.cumsum(counts, 0, reverse=True)
            above = cumulative - counts
            contains = (above < remaining) & (cumulative >= remaining)
            threshold |= (
                tl.sum(tl.where(contains, bins, 0), 0).to(tl.uint32) << shift
            )
            prefix |= tl.full((), digit_mask, tl.uint32) << shift
            remaining -= tl.sum(tl.where(contains, above, 0), 0)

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
                tl.store(output + position, packed, write)
                higher_base += higher_count
                equal_base += equal_count


@triton.jit
def _segment_size(length, PARTS: tl.constexpr):
    # Every full segment holds at least K entries, so the merge reads a compact prefix.
    return tl.maximum(_GROUP_TOPK, tl.cdiv(length, PARTS * 128) * 128)


@triton.jit
def _row_window(
    lengths,
    row_starts,
    row,
    stride_length,
    stride_start,
    backing_width,
    width,
    RAGGED: tl.constexpr,
):
    length = tl.maximum(tl.load(lengths + row * stride_length), 0)
    if RAGGED:
        start = tl.load(row_starts + row * stride_start).to(tl.int64)
        available = tl.where(
            start >= 0, tl.maximum(backing_width - start, 0), 0
        )
        length = tl.minimum(length, available).to(tl.int32)
    else:
        start = 0
    return start, tl.minimum(length, width)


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
    RADIX_BITS: tl.constexpr,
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
        _select(source, output, start, count, width, BLOCK, RADIX_BITS, False)


@triton.jit
def _merge_topk(
    lengths,
    row_starts,
    candidates,
    selected,
    stride_length,
    stride_start,
    backing_width,
    width,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    RADIX_BITS: tl.constexpr,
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
    _select(
        source,
        selected + row * _GROUP_TOPK,
        0,
        count,
        width,
        BLOCK,
        RADIX_BITS,
        True,
    )


@triton.jit
def _sort_topk(selected, output, width):
    row = tl.program_id(0)
    offsets = row * _GROUP_TOPK + tl.arange(0, _GROUP_TOPK)
    packed = tl.sort(tl.load(selected + offsets), descending=True)
    rank = (packed & ((1 << _INDEX_BITS) - 1)).to(tl.int32)
    tl.store(output + offsets, tl.where(rank != 0, width - rank, -1))


def _dsa_kpool_topk(
    scores,
    lengths,
    *,
    parts,
    segment_block,
    merge_block,
    warps,
    radix_bits=8,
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
        # These per-invocation buffers are tracked by PyTorch's capture allocator.
        candidates = torch.empty(
            (rows, parts, groups), device=scores.device, dtype=torch.int64
        )
        selected = torch.empty(
            (rows, groups), device=scores.device, dtype=torch.int64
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
            radix_bits,
            ragged,
            num_warps=warps,
            num_stages=1,
        )
        _merge_topk[(rows,)](
            lengths,
            starts,
            candidates,
            selected,
            lengths.stride(0),
            starts.stride(0),
            backing_width,
            width,
            parts,
            merge_block,
            radix_bits,
            ragged,
            num_warps=warps,
            num_stages=1,
        )
        _sort_topk[(rows,)](selected, indices, width, num_warps=4)
    return indices


def _local_width(backing_width, row_starts, max_group_length):
    if max_group_length is not None:
        return min(backing_width, max_group_length)
    if row_starts is None:
        return backing_width
    return min(backing_width, _MAX_GROUPS)


def _supported(scores, lengths, row_starts, max_group_length):
    return (
        scores.ndim == 2
        and scores.device.type != "cpu"
        and scores.dtype == torch.float32
        and scores.stride(1) == 1
        and 0
        < _local_width(scores.shape[1], row_starts, max_group_length)
        <= _MAX_GROUPS
        and lengths.shape == (scores.shape[0],)
        and lengths.device == scores.device
        and lengths.dtype == torch.int32
        and (
            row_starts is None
            or (
                row_starts.shape == lengths.shape
                and row_starts.device == scores.device
                and row_starts.dtype in (torch.int32, torch.int64)
            )
        )
    )


def dsa_kpool_topk(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    *,
    row_starts: Optional[torch.Tensor] = None,
    max_group_length: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Select up to 512 KPool groups per row and pad the int32 output with -1.

    Each int32 length counts valid groups in the corresponding FP32 score
    row. Optional device offsets identify windows in a concatenated table.
    The host-provided window bound applies to both paged and ragged inputs
    and can be at most 262,144 groups for an active window.

    IDs are relative to the window and ordered by descending score key.
    NaNs rank first. Equal scores, including signed zeros, keep input order.
    Unsupported layouts return None.
    """
    if not _supported(scores, lengths, row_starts, max_group_length):
        return None
    return _dsa_kpool_topk(
        scores,
        lengths,
        parts=16 if row_starts is None else 4,
        segment_block=2048,
        merge_block=4096,
        warps=8,
        row_starts=row_starts,
        max_group_length=max_group_length,
    )

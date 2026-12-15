# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from functools import lru_cache

import torch
import triton
import triton.language as tl

from ._qsa_score_scale import normalize_scores, scale_args


@triton.jit
def _four(x, rows: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (rows, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _relu(x):
    return tl.where(x < 0.0, 0.0, x)


@triton.jit
def _compact_indices(
    blocks,
    positions,
    lengths,
    output,
    block_row_stride: tl.constexpr,
    block_col_stride: tl.constexpr,
    pos_stride: tl.constexpr,
    len_stride: tl.constexpr,
    ratio: tl.constexpr,
    token_topk: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    selected = tl.load(
        blocks + row * block_row_stride + (col // ratio) * block_col_stride,
        col < token_topk,
        other=-1,
    ).to(tl.int64)
    limit = tl.load(lengths + row * len_stride).to(tl.int64)
    expanded = selected * ratio + col % ratio
    expanded = tl.where(
        (selected >= 0) & (expanded >= 0) & (expanded < limit), expanded, -1
    )

    visible = tl.load(positions + row * pos_stride).to(tl.int64) + 1
    remainder = visible % ratio
    tail_count = tl.where(remainder < 0, remainder + ratio, remainder)
    tail_offset = col - token_topk
    tail = visible - tail_count + tail_offset
    tail = tl.where((tail_offset < tail_count) & (tail < limit), tail, -1)
    value = tl.where(col < token_topk, expanded, tail)
    keep = (col < width) & (value >= 0)
    count = tl.cumsum(keep.to(tl.int32), axis=0)
    total = tl.sum(keep.to(tl.int32), axis=0)
    # Both groups retain the original sequence. Every destination is written
    # once.
    dst = tl.where(keep, count - 1, total + col - count)
    tl.store(output + row * width + dst, value.to(tl.int32), col < width)


def compact_indices(blocks, positions, lengths, ratio, token_topk):
    rows = blocks.size(0)
    width = token_topk + ratio - 1
    output = torch.empty(
        (rows, width), dtype=torch.int32, device=blocks.device
    )
    if rows and width:
        _compact_indices[(rows,)](
            blocks,
            positions,
            lengths,
            output,
            *blocks.stride(),
            positions.stride(0),
            lengths.stride(0),
            ratio,
            token_topk,
            width,
            triton.next_power_of_2(width),
            num_warps=4,
        )
    return output


@triton.jit
def _encode_score_keys(score, relative, valid):
    bits = score.to(tl.uint32, bitcast=True)
    # Preserve the MUSA radix order of signed zeros and their stable ranks.
    bits = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    bits = tl.where(score != score, 0xFFFFFFFF, bits)
    keys = (bits.to(tl.uint64) << 32) | (
        0xFFFFFFFF - relative.to(tl.uint32)
    ).to(tl.uint64)
    return tl.where(valid, keys, 0)


@triton.jit
def _decode_score_keys(ranked):
    return (0xFFFFFFFF - ranked.to(tl.uint32)).to(tl.int32)


@triton.jit
def _merge_sorted_runs(
    row_base, first, last, topk: tl.constexpr, width: tl.constexpr
):
    lane = tl.arange(0, width)
    reverse = width - 1 - lane
    ranked = tl.load(row_base + first * topk + lane, lane < topk, other=0).to(
        tl.uint64, bitcast=True
    )
    for part in range(first + 1, last):
        right = tl.load(
            row_base + part * topk + reverse, reverse < topk, other=0
        ).to(tl.uint64, bitcast=True)
        ranked = tl.bitonic_merge(tl.maximum(ranked, right), descending=True)
    return ranked


@triton.jit
def _merge_tile_groups(
    starts,
    ends,
    scratch,
    groups,
    output,
    start_stride: tl.constexpr,
    end_stride: tl.constexpr,
    zero_start: tl.constexpr,
    relative_width: tl.constexpr,
    tile: tl.constexpr,
    parts: tl.constexpr,
    topk: tl.constexpr,
    width: tl.constexpr,
    group_parts: tl.constexpr,
    total_groups: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    start = (
        0 if zero_start else tl.load(starts + row * start_stride).to(tl.int64)
    )
    end = tl.load(ends + row * end_stride).to(tl.int64)
    length = tl.minimum(end - start, relative_width)
    live = (length + tile - 1) // tile
    first = group * group_parts
    if (live > 1) & (first < live):
        lane = tl.arange(0, width)
        ranked = _merge_sorted_runs(
            scratch + row * parts * topk,
            first,
            tl.minimum(first + group_parts, live),
            topk,
            width,
        )
        if live <= group_parts:
            tl.store(
                output + row * topk + lane,
                _decode_score_keys(ranked),
                lane < topk,
            )
        else:
            tl.store(
                groups + (row * total_groups + group) * topk + lane,
                ranked.to(tl.int64, bitcast=True),
                lane < topk,
            )


@triton.jit
def _merge_parts(
    starts,
    ends,
    groups,
    output,
    start_stride: tl.constexpr,
    end_stride: tl.constexpr,
    zero_start: tl.constexpr,
    relative_width: tl.constexpr,
    group_size: tl.constexpr,
    total_groups: tl.constexpr,
    topk: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0)
    start = (
        0 if zero_start else tl.load(starts + row * start_stride).to(tl.int64)
    )
    end = tl.load(ends + row * end_stride).to(tl.int64)
    length = tl.minimum(end - start, relative_width)
    if length > group_size:
        live_groups = (length + group_size - 1) // group_size
        ranked = _merge_sorted_runs(
            groups + row * total_groups * topk, 0, live_groups, topk, width
        )
        lane = tl.arange(0, width)
        tl.store(
            output + row * topk + lane, _decode_score_keys(ranked), lane < topk
        )


def _merge_candidate_runs(
    starts, ends, scratch, output, capacity, tile, topk, zero_start
):
    rows, parts = scratch.shape[:2]
    if parts <= 1:
        return
    group_parts = 4
    groups_count = triton.cdiv(parts, group_parts)
    groups = torch.empty(
        (rows, groups_count, topk), device=output.device, dtype=torch.int64
    )
    width = triton.next_power_of_2(topk)
    _merge_tile_groups[(rows, groups_count)](
        starts,
        ends,
        scratch,
        groups,
        output,
        starts.stride(0),
        ends.stride(0),
        zero_start,
        capacity,
        tile,
        parts,
        topk,
        width,
        group_parts,
        groups_count,
        num_warps=4,
    )
    if groups_count > 1:
        _merge_parts[(rows,)](
            starts,
            ends,
            groups,
            output,
            starts.stride(0),
            ends.stride(0),
            zero_start,
            capacity,
            tile * group_parts,
            groups_count,
            topk,
            width,
            num_warps=4,
        )


@triton.jit
def _half(x, rows: tl.constexpr, width: tl.constexpr):
    return tl.split(tl.trans(tl.reshape(x, (rows, 2, width // 2)), (0, 2, 1)))


@triton.jit
def _accumulate_four(acc, qv, kv, tile: tl.constexpr):
    a, b, c, e = _four(qv, 4)
    u, v, w, x = _four(kv, tile)
    acc = tl.fma(a[:, None], u[None, :], acc)
    acc = tl.fma(b[:, None], v[None, :], acc)
    acc = tl.fma(c[:, None], w[None, :], acc)
    return tl.fma(e[:, None], x[None, :], acc)


@triton.jit
def _accumulate_eight(acc, qv, kv, tile: tl.constexpr):
    ql, qr = _half(qv, 4, 8)
    kl, kr = _half(kv, tile, 8)
    acc = _accumulate_four(acc, ql, kl, tile)
    return _accumulate_four(acc, qr, kr, tile)


@triton.jit
def _fused_score_topk(
    q,
    cache,
    table,
    visible,
    scratch,
    output,
    q_row: tl.constexpr,
    q_head: tl.constexpr,
    q_dim: tl.constexpr,
    page_count: tl.constexpr,
    cache_page: tl.constexpr,
    cache_token: tl.constexpr,
    cache_dim: tl.constexpr,
    table_row: tl.constexpr,
    page: tl.constexpr,
    capacity: tl.constexpr,
    dim: tl.constexpr,
    tile: tl.constexpr,
    parts: tl.constexpr,
    topk: tl.constexpr,
    rounding: tl.constexpr,
    fold_stripes: tl.constexpr,
    emit_runs: tl.constexpr = False,
):
    first, row = tl.program_id(0), tl.program_id(1)
    stripes = tl.num_programs(0)
    live = tl.minimum(tl.load(visible + row), capacity)
    rank = tl.arange(0, topk)
    running = tl.full((topk,), 0, tl.uint64)
    for part in range(first, tl.cdiv(live, tile), stripes):
        key = part * tile + tl.arange(0, tile)
        valid = key < live
        page_id = tl.load(
            table + row * table_row + key // page, valid, other=0
        )
        valid = valid & (page_id >= 0) & (page_id < page_count)
        address = (
            page_id.to(tl.int64) * cache_page + (key % page) * cache_token
        )
        head = tl.arange(0, 4)
        columns = tl.arange(0, 8)
        acc = tl.full((4, tile), 0.0, tl.float32)
        for block in tl.range(0, dim // 8):
            d = block * 8 + columns
            qv = tl.load(
                q + row * q_row + head[:, None] * q_head + d[None, :] * q_dim
            ).to(tl.float32)
            kv = tl.load(
                cache + address[:, None] + d[None, :] * cache_dim,
                valid[:, None],
                other=0,
            ).to(tl.float32)
            acc = _accumulate_eight(acc, qv, kv, tile)
        h0, h1, h2, h3 = _four(tl.trans(acc), tile)
        score = tl.full((tile,), 0.0, tl.float32)
        score = score + _relu(h0)
        score = score + _relu(h1)
        score = score + _relu(h2)
        score = score + _relu(h3)
        score = normalize_scores(score.reshape((1, tile)), rounding).reshape(
            (tile,)
        )
        ranked = tl.topk(_encode_score_keys(score, key, valid), topk)
        if fold_stripes:
            if part == first:
                running = ranked
            else:
                reverse = tl.gather(ranked, topk - 1 - rank, axis=0)
                running = tl.bitonic_merge(
                    tl.maximum(running, reverse), descending=True
                )
        elif live <= tile:
            tl.store(output + row * topk + rank, _decode_score_keys(ranked))
        else:
            tl.store(
                scratch + (row * parts + part) * topk + rank,
                ranked.to(tl.int64, bitcast=True),
            )
    if fold_stripes and first < tl.cdiv(live, tile):
        if not emit_runs and (live <= tile or stripes == 1):
            tl.store(output + row * topk + rank, _decode_score_keys(running))
        else:
            tl.store(
                scratch + (row * stripes + first) * topk + rank,
                running.to(tl.int64, bitcast=True),
            )
    if not emit_runs and (first == 0) & (live <= 0):
        tl.store(output + row * topk + rank, -1)


@lru_cache(maxsize=None)
def _processors(device):
    return torch.musa.get_device_properties(device).multi_processor_count


def _select_paged_score_topk(q, cache, table, visible, capacity, topk):
    rows, _, dim = q.shape
    tile = max(512, topk)
    parts = triton.cdiv(capacity, tile)
    blocks = torch.empty((rows, topk), device=q.device, dtype=torch.int32)
    # Bound the number of resident CTAs independently of the paged cache
    # capacity.
    # Every replay obtains the live length from the device.
    processors = _processors(q.device)
    stripes = min(parts, max(1, triton.cdiv(3 * processors, rows)))
    scratch = torch.empty(
        (rows, stripes, topk), device=q.device, dtype=torch.int64
    )
    _fused_score_topk[(stripes, rows)](
        q,
        cache,
        table,
        visible,
        scratch,
        blocks,
        *q.stride(),
        cache.shape[0],
        cache.stride(0),
        cache.stride(1),
        cache.stride(-1),
        table.stride(0),
        cache.shape[1],
        capacity,
        dim,
        tile,
        parts,
        topk,
        scale_args(dim),
        stripes < parts,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _merge_candidate_runs(
        visible,
        visible,
        scratch,
        blocks,
        min(capacity, stripes * tile),
        tile,
        topk,
        True,
    )
    return blocks


@triton.jit
def _finish_stripes(
    scratch,
    visible,
    positions,
    seq_lens,
    output,
    capacity: tl.constexpr,
    tile: tl.constexpr,
    stripes: tl.constexpr,
    topk: tl.constexpr,
    token_topk: tl.constexpr,
    ratio: tl.constexpr,
    final_width: tl.constexpr,
    block: tl.constexpr,
    sp: tl.constexpr,
    sl: tl.constexpr,
):
    row = tl.program_id(0)
    live = tl.minimum(tl.load(visible + row), capacity)
    n = tl.minimum(tl.cdiv(live, tile), stripes)
    ranked = tl.full((topk,), 0, tl.uint64)
    if n > 0:
        ranked = _merge_sorted_runs(
            scratch + row * stripes * topk, 0, n, topk, topk
        )
    col = tl.arange(0, block)
    block_col = tl.minimum(col // ratio, topk - 1)
    selected = tl.gather(ranked, block_col, axis=0)
    block_id = (0xFFFFFFFF - selected.to(tl.uint32)).to(tl.int32).to(tl.int64)
    limit = tl.load(seq_lens + row * sl).to(tl.int64)
    expanded = block_id * ratio + col % ratio
    expanded = tl.where(
        (block_id >= 0) & (expanded >= 0) & (expanded < limit), expanded, -1
    )

    visible = tl.load(positions + row * sp).to(tl.int64) + 1
    rem = visible % ratio
    tail_count = tl.where(rem < 0, rem + ratio, rem)
    offset = col - token_topk
    tail = visible - tail_count + offset
    tail = tl.where((offset < tail_count) & (tail < limit), tail, -1)
    value = tl.where(col < token_topk, expanded, tail)
    keep = (col < final_width) & (value >= 0)
    prefix = tl.cumsum(keep.to(tl.int32), axis=0)
    total = tl.sum(keep.to(tl.int32), axis=0)
    dst = tl.where(keep, prefix - 1, total + col - prefix)
    tl.store(
        output + row * final_width + dst, value.to(tl.int32), col < final_width
    )


def _paged_stripes_and_finish(
    q,
    cache,
    table,
    visible,
    positions,
    lens,
    capacity,
    token_topk,
    ratio,
    topk,
    tile,
    stripes,
):
    rows, _, dim = q.shape
    parts = triton.cdiv(capacity, tile)
    width = token_topk + ratio - 1
    output = torch.empty((rows, width), device=q.device, dtype=torch.int32)
    scratch = torch.empty(
        (rows, stripes, topk), device=q.device, dtype=torch.int64
    )
    _fused_score_topk[(stripes, rows)](
        q,
        cache,
        table,
        visible,
        scratch,
        output,
        *q.stride(),
        cache.shape[0],
        cache.stride(0),
        cache.stride(1),
        cache.stride(-1),
        table.stride(0),
        cache.shape[1],
        capacity,
        dim,
        tile,
        parts,
        topk,
        scale_args(dim),
        True,
        True,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _finish_stripes[(rows,)](
        scratch,
        visible,
        positions,
        lens,
        output,
        capacity,
        tile,
        stripes,
        topk,
        token_topk,
        ratio,
        width,
        triton.next_power_of_2(width),
        positions.stride(0),
        lens.stride(0),
        num_warps=4,
    )
    return output


def qsa_paged_decode_indexer(
    q,
    keys,
    table,
    visible,
    positions,
    sequence_lengths,
    capacity,
    token_topk,
    ratio,
):
    """Return stable expanded token IDs from paged compressed keys.

    The four BF16 query heads are scored with ordered FP32 FMA and ReLU-sum.
    Ties prefer the smaller logical group. The incomplete current group is
    appended after the selected groups. All lengths and page IDs are read
    from device memory on each replay.
    """
    if (
        q.ndim != 3
        or q.shape[1] != 4
        or not q.shape[2]
        or q.shape[2] % 8
        or keys.ndim != 4
        or keys.shape[2:] != (1, q.shape[2])
        or not keys.shape[1]
        or q.device.type != "musa"
        or q.dtype != torch.bfloat16
        or keys.dtype != q.dtype
        or table.ndim != 2
        or table.shape[0] != q.shape[0]
        or table.stride(1) != 1
        or any(
            t.device != q.device
            for t in (keys, table, visible, positions, sequence_lengths)
        )
        or any(
            t.shape != (q.shape[0],)
            for t in (visible, positions, sequence_lengths)
        )
        or any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (table, visible, positions, sequence_lengths)
        )
        or not visible.is_contiguous()
        or not 0 < capacity <= table.shape[1] * keys.shape[1]
        or not 0 < ratio
        or token_topk <= 0
    ):
        raise ValueError(
            "invalid paged score, selection or expansion metadata"
        )
    topk = triton.cdiv(token_topk, ratio)
    if topk > 1024 or topk != triton.next_power_of_2(topk):
        raise NotImplementedError(
            "group top-k must be a power of two up to 1024"
        )
    rows = q.size(0)
    if not rows:
        return torch.empty(
            (0, token_topk + ratio - 1), dtype=torch.int32, device=q.device
        )
    tile = max(512, topk)
    stripes = min(
        triton.cdiv(capacity, tile),
        max(1, triton.cdiv(3 * _processors(q.device), rows)),
    )
    if stripes <= 8:
        return _paged_stripes_and_finish(
            q,
            keys,
            table,
            visible,
            positions,
            sequence_lengths,
            capacity,
            token_topk,
            ratio,
            topk,
            tile,
            stripes,
        )
    blocks = _select_paged_score_topk(q, keys, table, visible, capacity, topk)
    return compact_indices(
        blocks, positions, sequence_lengths, ratio, token_topk
    )


__all__ = ["qsa_paged_decode_indexer"]

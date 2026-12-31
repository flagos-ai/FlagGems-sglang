# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Dense DSV4 prefill selection for the T-Head PPU backend."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["width", "score_stride", "tiles"])
def _select_tiles(
    scores,
    lengths,
    scratch,
    width,
    score_stride,
    length_stride,
    tiles,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    idx = tile * BLOCK + lane
    length = tl.load(lengths + row * length_stride)
    visible = (idx < width) & (idx < length)
    score = tl.load(
        scores + row * score_stride + idx, visible, -float("inf")
    ).to(tl.float32)

    # Sort by descending score, then by ascending input column for ties.
    bits = tl.where(score == 0, 0.0, score).to(tl.uint32, bitcast=True)
    order = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    key = (order.to(tl.uint64) << 32) | (0xFFFFFFFF - idx.to(tl.uint32)).to(
        tl.uint64
    )
    key = tl.sort(
        tl.where(visible & (score == score), key, 0), descending=True
    )
    tl.store(scratch + (row * tiles + tile) * KEEP + lane, key, lane < KEEP)


@triton.jit(do_not_specialize=["width", "tiles"])
def _merge_tiles(
    scratch, out, width, tiles, BLOCK: tl.constexpr, KEEP: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    col = tile * BLOCK + lane
    key = tl.load(scratch + row * width + col, col < width, 0)
    key = tl.sort(key, descending=True)
    tl.store(out + (row * tiles + tile) * KEEP + lane, key, lane < KEEP)


@triton.jit(do_not_specialize=["width", "output_rows"])
def _write_topk(
    scratch,
    rows,
    slots,
    pages,
    raw,
    width,
    k,
    output_rows,
    row_stride,
    slot_stride,
    page_stride0,
    page_stride1,
    raw_stride0,
    raw_stride1,
    BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    WITH_RAW: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    lane = tl.arange(0, OUTPUT_BLOCK)
    keys = tl.load(scratch + row * width + col, col < width, 0)
    keys = tl.sort(keys, descending=True)
    key = tl.gather(keys, lane, axis=0)
    pos = (0xFFFFFFFF - key.to(tl.uint32)).to(tl.int32)
    valid = (lane < k) & (key != 0)
    missing = 2147483647
    pos = tl.sort(tl.where(valid, pos, missing), descending=False)
    selected = pos != missing
    slot = tl.load(
        slots + pos.to(tl.int64) * slot_stride, (lane < k) & selected, -1
    )
    dst = tl.load(rows + row * row_stride).to(tl.int64)
    write = (lane < k) & (dst >= 0) & (dst < output_rows)
    tl.store(pages + dst * page_stride0 + lane * page_stride1, slot, write)
    if WITH_RAW:
        tl.store(
            raw + dst * raw_stride0 + lane * raw_stride1,
            tl.where(selected, pos, -1),
            write,
        )


def can_dsv4_prefill_topk(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
    pages: torch.Tensor,
    raw: torch.Tensor,
    k: int,
) -> bool:
    """Whether the wide, dense eager selection variant accepts this layout."""
    if (
        scores.ndim != 2
        or not scores.is_cuda
        or scores.dtype not in (torch.bfloat16, torch.float32)
        or scores.stride(1) != 1
        or scores.shape[1] < 4096
        or not isinstance(k, int)
        or not 0 < k <= 512
    ):
        return False

    for vector, size in (
        (lengths, scores.shape[0]),
        (rows, scores.shape[0]),
        (slots, scores.shape[1]),
    ):
        if (
            vector.ndim != 1
            or vector.shape[0] != size
            or vector.device != scores.device
            or vector.dtype not in (torch.int32, torch.int64)
        ):
            return False

    if (
        pages.ndim != 2
        or pages.device != scores.device
        or pages.dtype != torch.int32
        or pages.shape[1] < k
    ):
        return False

    return raw is None or (
        raw.ndim == 2
        and raw.dtype == torch.int32
        and raw.device == scores.device
        and raw.shape[0] == pages.shape[0]
        and raw.shape[1] >= k
    )


def dsv4_prefill_topk(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
    pages: torch.Tensor,
    raw: torch.Tensor,
    k: int,
) -> None:
    """Write the selected physical slots and optional raw columns in place.

    Select up to k entries from each row's causal prefix, preferring a lower
    input column at equal score. Emit the selected columns in ascending order
    and fill the remaining entries with -1. NaNs are excluded; a visible
    negative infinity remains a candidate. Only the first k columns at the
    designated, distinct output rows are written. The caller owns its input
    and output buffers and supplies the dense logical-column-to-slot map.
    """
    if not can_dsv4_prefill_topk(scores, lengths, rows, slots, pages, raw, k):
        raise ValueError("unsupported wide DSV4 prefill selection layout")

    batch, width = scores.shape
    if not batch:
        return
    block = max(2048, triton.next_power_of_2(2 * k))
    tiles = triton.cdiv(width, block)
    with torch.cuda.device(scores.device):
        scratch = torch.empty(
            (batch, tiles * k), dtype=torch.uint64, device=scores.device
        )
        _select_tiles[(batch, tiles)](
            scores,
            lengths,
            scratch,
            width,
            scores.stride(0),
            lengths.stride(0),
            tiles,
            block,
            k,
            num_warps=4,
        )
        kept = tiles * k
        while kept > block:
            tiles = triton.cdiv(kept, block)
            dest = torch.empty(
                (batch, tiles * k), dtype=torch.uint64, device=scores.device
            )
            _merge_tiles[(batch, tiles)](
                scratch,
                dest,
                kept,
                tiles,
                block,
                k,
                num_warps=4,
            )
            scratch, kept = dest, tiles * k
        raw_strides = raw.stride() if raw is not None else (0, 0)
        _write_topk[(batch,)](
            scratch,
            rows,
            slots,
            pages,
            raw if raw is not None else pages,
            kept,
            k,
            pages.shape[0],
            rows.stride(0),
            slots.stride(0),
            *pages.stride(),
            *raw_strides,
            block,
            triton.next_power_of_2(k),
            raw is not None,
            num_warps=4,
        )


__all__ = ["can_dsv4_prefill_topk", "dsv4_prefill_topk"]

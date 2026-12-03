# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MUSA draft argmax with optional in-place position advance."""

import torch
import triton
import triton.language as tl

__all__ = ["draft_topk1_inplace"]


@triton.jit
def _argmax_first_nan(values, valid, size: tl.constexpr):
    lane = tl.arange(0, size)
    is_nan = valid & (values != values)
    first_nan = tl.min(tl.where(is_nan, lane, size), axis=0)
    numeric = tl.where(valid & ~is_nan, values, -float("inf"))
    index = tl.argmax(numeric, axis=0, tie_break_left=True)
    return tl.where(first_nan < size, first_nan, index)


@triton.jit
def _store_selection(
    row,
    index,
    probabilities,
    indices,
    positions,
    POS_STRIDE: tl.constexpr,
    UPDATE_POS: tl.constexpr,
):
    tl.store(probabilities + row, 1.0)
    tl.store(indices + row, index.to(tl.int64))
    if UPDATE_POS:
        ptr = positions + row * POS_STRIDE
        tl.store(ptr, tl.load(ptr) + 1)


@triton.jit(do_not_specialize=["width"])
def _draft_direct(
    logits,
    positions,
    probabilities,
    indices,
    width,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    UPDATE_POS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(
        logits + row.to(tl.int64) * ROW_STRIDE + col * COL_STRIDE,
        col < width,
        other=-float("inf"),
    ).to(tl.float32)
    index = _argmax_first_nan(values, col < width, BLOCK)
    _store_selection(
        row, index, probabilities, indices, positions, POS_STRIDE, UPDATE_POS
    )


@triton.jit(do_not_specialize=["width"])
def _draft_partials(
    logits,
    values,
    indices,
    width,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    base = logits + row.to(tl.int64) * ROW_STRIDE
    scores = tl.load(
        base + cols * COL_STRIDE, cols < width, other=-float("inf")
    ).to(tl.float32)
    winner = part * BLOCK + _argmax_first_nan(scores, cols < width, BLOCK)
    value = tl.load(base + winner * COL_STRIDE).to(tl.float32)
    tl.store(values + row * PARTS + part, value)
    tl.store(indices + row * PARTS + part, winner)


@triton.jit
def _finalize_draft(
    values,
    partial_indices,
    positions,
    probabilities,
    indices,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    UPDATE_POS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    scores = tl.load(
        values + row * PARTS + col, col < PARTS, other=-float("inf")
    )
    best = _argmax_first_nan(scores, col < PARTS, BLOCK)
    winner = tl.load(partial_indices + row * PARTS + best)
    _store_selection(
        row, winner, probabilities, indices, positions, POS_STRIDE, UPDATE_POS
    )


def draft_topk1_inplace(
    logits: torch.Tensor, positions: torch.Tensor | None = None
):
    """Return unit probabilities and int64 first-max indices, advancing positions.

    NaNs sort ahead of numeric inputs. Both NaN and value ties choose the
    first index. If present, positions is the caller's independent state
    buffer and advances by one on the current stream.
    """
    if logits.ndim != 2 or logits.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError(
            "Draft vocabulary selection requires two-dimensional floating logits"
        )
    rows, width = logits.shape
    if width <= 0 or width >= 2**31:
        raise ValueError(
            "Expected nonempty vocabulary that fits int32 partial indices"
        )
    if positions is not None and (
        positions.shape != (rows,)
        or positions.device != logits.device
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.stride(0) <= 0
    ):
        raise ValueError("Invalid draft positions")
    topk_p = torch.empty((rows, 1), dtype=torch.float32, device=logits.device)
    topk_index = torch.empty(
        (rows, 1), dtype=torch.int64, device=logits.device
    )
    if not rows:
        return topk_p, topk_index
    update = positions is not None
    position_stride = positions.stride(0) if update else 1
    pos = positions if update else topk_index

    tile = 2048
    if width <= tile:
        _draft_direct[(rows,)](
            logits,
            pos,
            topk_p,
            topk_index,
            width,
            *logits.stride(),
            position_stride,
            update,
            triton.next_power_of_2(width),
            num_warps=4,
            num_stages=1,
        )
    else:
        parts = triton.cdiv(width, tile)
        values = torch.empty(
            (rows, parts), dtype=torch.float32, device=logits.device
        )
        indices = torch.empty(
            (rows, parts), dtype=torch.int32, device=logits.device
        )
        _draft_partials[(rows, parts)](
            logits,
            values,
            indices,
            width,
            *logits.stride(),
            parts,
            tile,
            num_warps=4,
            num_stages=1,
        )
        _finalize_draft[(rows,)](
            values,
            indices,
            pos,
            topk_p,
            topk_index,
            parts,
            triton.next_power_of_2(parts),
            position_stride,
            update,
            num_warps=4,
            num_stages=1,
        )
    return topk_p, topk_index

# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Row pieces for the CDNA3 (gfx942) hidden-dim norm kernels.

A row of D elements is held as up to three power-of-two pieces, largest
first, instead of one block padded to the next power of two: 3072 is 2048 +
1024 and 7168 is 4096 + 2048 + 1024, so no lane loads, converts or rounds
padding. The third piece is padded only when what is left after two pieces
is not a power of two (3000 is 2048 + 512 + 440 in a piece of 512). A kernel
loads every piece, reduces them together and then normalizes and stores
each one. ``plan`` adjusts an op's launch to the pieces of a width.
"""

import functools

import triton
import triton.language as tl

from ._bf16 import to_bf16


@functools.lru_cache(maxsize=4096)
def pieces(d, warps, size, single=False):
    """Piece sizes of a d-wide row and whether to fold their squares.

    Folding sums each piece's squares down to the smallest piece's width and
    reduces once across lanes instead of once per piece. It pays only while
    the folded elements of every piece sit in the same thread: a wave covers
    64 lanes of 16 bytes, and a piece wide enough for several waves spreads
    them along the row. ``single`` asks for one padded piece instead.
    """
    if single:
        return (1 << (d - 1).bit_length(), 0, 0, False)
    p0 = 1 << (d.bit_length() - 1)
    rest = d - p0
    if not rest:
        return (p0, 0, 0, False)
    p1 = 1 << (rest.bit_length() - 1)
    rest -= p1
    p2 = 1 << (rest - 1).bit_length() if rest else 0
    span = 64 * 16 // size
    q = p2 or p1
    fold = all(
        q >= span * min(warps, max(1, p // span)) for p in (p0, p1, p2) if p
    )
    return (p0, p1, p2, fold)


def narrow_rows(row_bytes):
    """Rows per program that give a narrow row's program about 2 KB."""
    rows = 1
    while rows * row_bytes < 2048:
        rows *= 2
    return rows


@functools.lru_cache(maxsize=4096)
def plan(d, rows, warps, size, cap, any_waves=1, exact_waves=4):
    """Adjust an op's rows per program and warps to the pieces of width d.

    Returns (rows, warps, single, changed). Unless a row of several pieces
    folds its squares, every piece takes its own reduction across waves,
    which was up to 1.5x slower than the master op on some widths. So a row
    of several pieces runs on at most ``any_waves`` waves, or on at most
    ``exact_waves`` when no piece is padded, or folds. Starting from the
    op's choice, warps are halved (keeping a wave per row), then the program
    takes one row and its warps are halved, until that holds within ``cap``
    elements per thread and row. Failing that, or when padding costs at most
    an eighth, the row is one padded piece.
    """
    p = pieces(d, warps, size)
    if not p[1]:
        return rows, warps, False, False
    pad = 1 << (d - 1).bit_length()
    if 8 * pad <= 9 * d:
        return rows, min(warps, max(1, pad // 1024)), True, False
    exact = p[0] + p[1] + p[2] == d
    tries = [(rows, warps)]
    w = warps // 2
    while w >= rows:
        tries.append((rows, w))
        w //= 2
    w = max(1, warps // rows) if rows > 1 else 0
    while w:
        tries.append((1, w))
        w //= 2
    for r, w in tries:
        ok = (
            w <= any_waves
            or (exact and w <= exact_waves)
            or pieces(d, w, size)[3]
        )
        if ok and r * d <= 64 * w * cap:
            return r, w, False, (r, w) != (rows, warps)
    w = max(1, pad // (64 * cap))
    return 1, min(16, 1 << (w.bit_length() - 1)), True, True


@triton.jit
def load_rows(
    ptr,
    rows,
    rmask,
    OFF: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    STRIDE,
    ROWS_FULL: tl.constexpr,
    CACHE: tl.constexpr,
):
    cols = OFF + tl.arange(0, P)
    p = ptr + rows[:, None] * STRIDE + cols[None, :]
    if OFF + P <= D:
        if ROWS_FULL:
            v = tl.load(p, cache_modifier=CACHE)
        else:
            v = tl.load(p, rmask[:, None], other=0.0, cache_modifier=CACHE)
    else:
        m = rmask[:, None] & (cols < D)[None, :]
        v = tl.load(p, m, other=0.0, cache_modifier=CACHE)
    return v.to(tl.float32)


@triton.jit
def load_pieces(
    ptr,
    rows,
    rmask,
    P0: tl.constexpr,
    P1: tl.constexpr,
    P2: tl.constexpr,
    D: tl.constexpr,
    STRIDE,
    ROWS_FULL: tl.constexpr,
    CACHE: tl.constexpr,
):
    # All pieces are loaded before any reduction, so their latencies overlap.
    x0 = load_rows(ptr, rows, rmask, 0, P0, D, STRIDE, ROWS_FULL, CACHE)
    x1 = x0
    x2 = x0
    if P1 > 0:
        x1 = load_rows(ptr, rows, rmask, P0, P1, D, STRIDE, ROWS_FULL, CACHE)
    if P2 > 0:
        o: tl.constexpr = P0 + P1
        x2 = load_rows(ptr, rows, rmask, o, P2, D, STRIDE, ROWS_FULL, CACHE)
    return x0, x1, x2


@triton.jit
def _fold(x, P: tl.constexpr, Q: tl.constexpr):
    if P == Q:
        return x
    else:
        return tl.sum(tl.reshape(x, (x.shape[0], P // Q, Q)), 1)


@triton.jit
def sum_squares(
    x0, x1, x2, P1: tl.constexpr, P2: tl.constexpr, FOLD: tl.constexpr
):
    P0: tl.constexpr = x0.shape[1]
    if FOLD:
        if P2 > 0:
            acc = _fold(x0 * x0, P0, P2) + _fold(x1 * x1, P1, P2) + x2 * x2
        elif P1 > 0:
            acc = _fold(x0 * x0, P0, P1) + x1 * x1
        else:
            acc = x0 * x0
        ss = tl.sum(acc, 1)
    else:
        ss = tl.sum(x0 * x0, 1)
        if P1 > 0:
            ss += tl.sum(x1 * x1, 1)
        if P2 > 0:
            ss += tl.sum(x2 * x2, 1)
    return ss


@triton.jit
def load_cols(ptr, OFF: tl.constexpr, P: tl.constexpr, D: tl.constexpr):
    cols = OFF + tl.arange(0, P)
    if OFF + P <= D:
        v = tl.load(ptr + cols)
    else:
        v = tl.load(ptr + cols, cols < D, other=0.0)
    return v.to(tl.float32)[None, :]


@triton.jit
def store_rows(
    ptr,
    rows,
    rmask,
    y,
    OFF: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    STRIDE,
    ROWS_FULL: tl.constexpr,
    BF16: tl.constexpr,
    CACHE: tl.constexpr,
):
    cols = OFF + tl.arange(0, P)
    p = ptr + rows[:, None] * STRIDE + cols[None, :]
    if BF16:
        v = to_bf16(y)
    else:
        v = y.to(ptr.dtype.element_ty)
    if OFF + P <= D:
        if ROWS_FULL:
            tl.store(p, v, cache_modifier=CACHE)
        else:
            tl.store(p, v, rmask[:, None], cache_modifier=CACHE)
    else:
        m = rmask[:, None] & (cols < D)[None, :]
        tl.store(p, v, m, cache_modifier=CACHE)

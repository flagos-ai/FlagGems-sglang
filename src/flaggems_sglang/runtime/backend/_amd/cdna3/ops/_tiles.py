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

"""Rows cut into tiles that fill every lane, for CDNA3 (gfx942) kernels.

A norm followed by a modulation is bound by the vector ALU on this GPU more
than by memory, so these helpers save vector instructions. The largest waste
is data that moves between lanes because two operations lay a tensor out
differently. A tile therefore names its lanes: it is an [L, rows, C] tensor in
which lane l of the program holds the C consecutive elements l * C ... of each
row. (Lanes come first because the compiler hands lanes to the leading one of
the dimensions that are not contiguous in memory.) A wave loads 64 lanes of 16
bytes, so a row of 2-byte elements is whole tiles with C = 8 and a tail tile
with C = 1, 2, 4 or 8, whatever its rest needs.

The compiler only emits 16-byte accesses for rows that it can prove to start at
a multiple of 16 bytes, which takes a width that is a multiple of 8. Other
widths work, but their accesses are split and can take several times as long.

In a kernel a row is the tuple of its tiles and ``T`` is what tiling returns.
"""

import functools

import triton
import triton.language as tl


@functools.lru_cache(maxsize=4096)
def tiling(d, warps):
    """T of a row of d 2-byte elements: (d, lanes, whole tiles, C of the tail
    or 0, number of tiles, whether lanes of the tail lack elements)."""
    lanes = 64 * warps
    whole, rest = divmod(d, 8 * lanes)
    per_lane = (rest + lanes - 1) // lanes
    tail = 1 << (per_lane - 1).bit_length() if rest else 0
    return d, lanes, whole, tail, whole + (rest > 0), rest != tail * lanes


@triton.jit
def _columns(k: tl.constexpr, T: tl.constexpr):
    L: tl.constexpr = T[1]
    K: tl.constexpr = T[2]
    C1: tl.constexpr = T[3]
    C: tl.constexpr = 8 if k < K else C1
    lane = tl.arange(0, L)[:, None, None]
    return k * 8 * L + lane * C + tl.arange(0, C)[None, None, :]


@triton.jit
def _inside(T: tl.constexpr):
    """Which elements of the tail exist: one test per lane where it can be."""
    L: tl.constexpr = T[1]
    C1: tl.constexpr = T[3]
    REST: tl.constexpr = T[0] - T[2] * 8 * L
    lane = tl.arange(0, L)[:, None, None]
    if REST % C1 == 0:
        return lane < REST // C1
    else:
        return lane * C1 + tl.arange(0, C1)[None, None, :] < REST


@triton.jit
def load_tile(ptr, k: tl.constexpr, T: tl.constexpr, CACHE: tl.constexpr):
    """Tile k of the rows at ptr, a pointer or [1, rows, 1] pointers."""
    K: tl.constexpr = T[2]
    MASKED: tl.constexpr = T[5]
    p = ptr + _columns(k, T)
    if k < K or not MASKED:
        return tl.load(p, cache_modifier=CACHE)
    else:
        return tl.load(p, _inside(T), other=0.0, cache_modifier=CACHE)


@triton.jit
def load_row(ptr, T: tl.constexpr, CACHE: tl.constexpr):
    TILES: tl.constexpr = T[4]
    row = ()
    for k in tl.static_range(TILES):
        row += (load_tile(ptr, k, T, CACHE),)
    return row


@triton.jit
def store_tile(ptr, v, live, k: tl.constexpr, T: tl.constexpr):
    """Store tile k of the rows at ptr where live, or all of it for None."""
    K: tl.constexpr = T[2]
    MASKED: tl.constexpr = T[5]
    p = ptr + _columns(k, T)
    if k < K or not MASKED:
        tl.store(p, v, live, cache_modifier=".cs")
    elif live is None:
        tl.store(p, v, _inside(T), cache_modifier=".cs")
    else:
        tl.store(p, v, live & _inside(T), cache_modifier=".cs")


@triton.jit
def to_fp32(row, T: tl.constexpr):
    TILES: tl.constexpr = T[4]
    out = ()
    for k in tl.static_range(TILES):
        out += (row[k].to(tl.float32),)
    return out


@triton.jit
def _halve(v):
    """[L, N, C] -> [L, N, C / 2]: every lane adds its two halves."""
    L: tl.constexpr = v.shape[0]
    N: tl.constexpr = v.shape[1]
    H: tl.constexpr = v.shape[2] // 2
    u = tl.permute(tl.reshape(v, (L, N, 2, H)), (0, 1, 3, 2))
    a, b = tl.split(u)
    return a + b


@triton.jit
def _fold(v, C: tl.constexpr):
    if v.shape[2] == C:
        return v
    else:
        return _fold(_halve(v), C)


@triton.jit
def _widen(v):
    """[L, N, C] -> [L, N, 8]: every lane's C values, then -0.0."""
    L: tl.constexpr = v.shape[0]
    N: tl.constexpr = v.shape[1]
    C: tl.constexpr = v.shape[2]
    if C == 8:
        return v
    else:
        # tl.full turns the constant -0.0 into 0.0.
        zero = tl.full((L, N, C), 0x80000000, tl.uint32)
        u = tl.join(v, zero.to(tl.float32, bitcast=True))
        u = tl.permute(u, (0, 1, 3, 2))
        return _widen(tl.reshape(u, (L, N, C * 2)))


@triton.jit
def _reduce(acc):
    """Sum an accumulated tile over C and lanes.

    Lanes fold their own values with independent additions, which the compiler
    packs two to an instruction, and lanes are crossed once. That reduction
    takes a tensor laid out as a whole tile, or the compiler would convert
    every tile its result is applied to; the -0.0 that fill it up cost
    nothing, as adding -0.0 is the identity.
    """
    return tl.sum(tl.sum(_widen(_fold(acc, 1)), 2), 0)


@triton.jit
def fold_row(row, T: tl.constexpr):
    """Sums of the [L, rows, C] tiles of rows in every lane: [L, rows, 1]."""
    K: tl.constexpr = T[2]
    C1: tl.constexpr = T[3]
    acc = row[0]
    for k in tl.static_range(1, K):
        acc = acc + row[k]
    if K > 0 and C1 > 0:
        acc = _fold(acc, C1) + row[K]
    return _fold(acc, 1)


@triton.jit
def sum_row(row, T: tl.constexpr):
    """Sums of rows, as a [rows] tensor."""
    return _reduce(fold_row(row, T))


@triton.jit
def total(part):
    """The sum of all of a [L, rows, 1] tensor for a power of two of rows. They
    are added inside the lanes first, so that only one value crosses these."""
    L: tl.constexpr = part.shape[0]
    N: tl.constexpr = part.shape[1]
    if N == 1:
        return tl.sum(_reduce(part))
    else:
        a, b = tl.split(tl.reshape(part, (L, N // 2, 1, 2)))
        return total(a + b)


@triton.jit
def fold_squares(row, T: tl.constexpr):
    """Sums of the squares inside the lanes, [L, rows, 1]: one fma for each
    product and its addition."""
    K: tl.constexpr = T[2]
    C1: tl.constexpr = T[3]
    acc = row[0] * row[0]
    for k in tl.static_range(1, K):
        acc = tl.math.fma(row[k], row[k], acc)
    if K > 0 and C1 > 0:
        acc = tl.math.fma(row[K], row[K], _fold(acc, C1))
    return _fold(acc, 1)


@triton.jit
def sum_squares(row, T: tl.constexpr):
    """sum_row of the squares."""
    return _reduce(fold_squares(row, T))


@triton.jit
def _halves(v):
    """[N, 2 C] -> two [N, C]."""
    N: tl.constexpr = v.shape[0]
    C: tl.constexpr = v.shape[1] // 2
    return tl.split(tl.permute(tl.reshape(v, (N, 2, C)), (0, 2, 1)))


@triton.jit
def sum_across(parts, R: tl.constexpr):
    """Sums over the lanes of R (1 or 2) results of fold_squares, [rows, 1]
    each. The lanes are crossed once for both."""
    if R == 1:
        v = parts[0]
    else:
        L: tl.constexpr = parts[0].shape[0]
        N: tl.constexpr = parts[0].shape[1]
        v = tl.reshape(tl.join(parts[0], parts[1]), (L, N, 2))
    a, _b = _halves(tl.sum(_widen(v), 0))
    c, _d = _halves(a)
    p, q = _halves(c)
    return p, q


@triton.jit
def divide(s, D: tl.constexpr):
    """s / D for a constant integer D in five instructions instead of eleven.

    s * RN(1 / D) corrected once by its exact remainder is the correctly
    rounded quotient (Markstein); an infinite s keeps its first quotient. For
    |s| >= 1e-30 it equals s / D on every fp32 s for 13 values of D, and on
    2^17 random s for each D from 32 to 16384. Below, it is off by at most the
    last place of a subnormal.
    """
    RCP: tl.constexpr = 1.0 / D
    q = s * RCP
    r = tl.math.fma(q, -D + 0.0, s)
    return tl.where(tl.abs(q) == float("inf"), q, tl.math.fma(r, RCP, q))


@triton.jit
def scale_up(x, w):
    """x * (1.0 + w) in one instruction, for a finite x and a bf16 w in fp32.

    1 + w is exact in fp32 for 2^-16 <= |w| < 2^24 and for 0, so the fma is
    the same product, also rounded once. For other w the two can differ in the
    last place.
    """
    return tl.math.fma(x, w, x)


@triton.jit
def layer_norm(x, T: tl.constexpr, EPS: tl.constexpr):
    """(x - mean, 1 / sqrt(var + EPS)) of an fp32 row."""
    D: tl.constexpr = T[0]
    K: tl.constexpr = T[2]
    TILES: tl.constexpr = T[4]
    MASKED: tl.constexpr = T[5]
    mean = divide(sum_row(x, T), D)[None, :, None]
    z = ()
    for k in tl.static_range(TILES):
        if k < K or not MASKED:
            z += (x[k] - mean,)
        else:
            # The lanes without elements hold zeros and must keep them.
            z += (x[k] - tl.where(_inside(T), mean, 0.0),)
    var = divide(sum_squares(z, T), D)
    return z, tl.rsqrt(var + EPS)[None, :, None]

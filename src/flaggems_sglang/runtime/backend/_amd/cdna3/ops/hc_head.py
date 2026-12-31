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

"""hc_head for CDNA3 (gfx942).

The generic op has a program per token, which reads all of hc_fn. That is 458
KB for the 4 x 7168 rows of the benchmark and makes the L2 cache the
bottleneck; the two kernels _mix and _gather let up to 8 tokens share each
read. Few and short rows do not pay for a second launch. For them _fused does
all in one program per token, which reads the row once instead of twice.
"""

import functools

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.hc_head import hc_head as _generic

from ._bf16 import to_bf16


@triton.jit
def _split_columns(v):
    """[L, N, C] -> C tensors [L, 1, N]."""
    L: tl.constexpr = v.shape[0]
    N: tl.constexpr = v.shape[1]
    H: tl.constexpr = v.shape[2] // 2
    if H == 0:
        return (tl.reshape(v, (L, 1, N)),)
    else:
        u = tl.permute(tl.reshape(v, (L, N, 2, H)), (0, 1, 3, 2))
        a, b = tl.split(u)
        return _split_columns(a) + _split_columns(b)


@triton.jit
def _add_products(sums, x, fn, c: tl.constexpr, HC: tl.constexpr):
    out = ()
    for i in tl.static_range(HC):
        out += (tl.math.fma(x, fn[i][c], sums[i]),)
    return out + (tl.math.fma(x, x, sums[HC]),)


@triton.jit
def _pack(a, b):
    """[N, C], [N, C] -> [N, 2 C]."""
    N: tl.constexpr = a.shape[0]
    C: tl.constexpr = a.shape[1]
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (N, 2 * C))


@triton.jit(do_not_specialize=["T"])
def _mix(X, FN, PART, T, META: tl.constexpr):
    """Dot products with the rows of hc_fn and sums of squares, for N tokens
    and a slice of their flat rows.

    A lane keeps one sum per token and dot product; as loop-carried values the
    compiler pairs those of neighboring tokens for its packed fma.
    """
    HC: tl.constexpr = META[0]
    D: tl.constexpr = META[1]
    N: tl.constexpr = META[2]
    SLICE: tl.constexpr = META[3]
    SLICES: tl.constexpr = META[4]
    lane = tl.arange(0, 64)[:, None, None]
    c8 = lane * 8 + tl.arange(0, 8)[None, None, :]
    c4 = lane * 8 + tl.arange(0, 4)[None, None, :]
    token = tl.program_id(1) * N + tl.arange(0, N)
    start = tl.program_id(0) * SLICE
    if D % SLICE == 0:
        end = SLICE
    else:
        end = tl.minimum(SLICE, D - start)
    at = (tl.minimum(token, T - 1) * D)[None, :, None] + start
    sums = ()
    for _i in tl.static_range(HC + 1):
        sums += (tl.zeros((64, 1, N), tl.float32),)
    for e in tl.range(0, end, 512):
        x = _split_columns(tl.load(X + at + e + c8))
        fn = ()
        for i in tl.static_range(HC):
            # Loads of 16 bytes a lane, on the lanes of x.
            p = FN + i * D + start + e
            lo, hi = tl.load(p + c4), tl.load(p + 4 + c4)
            fn += (_split_columns(lo) + _split_columns(hi),)
        for c in tl.static_range(8):
            sums = _add_products(sums, x[c].to(tl.float32), fn, c, HC)
    s = ()
    for i in tl.static_range(HC + 1):
        s += (tl.reshape(tl.sum(sums[i], 0), (N, 1)),)
    # With two branches, columns 2 and 3 repeat the second dot product.
    lo = _pack(_pack(s[0], s[1]), _pack(s[HC // 2], s[HC - 1]))
    hi = _pack(_pack(s[HC], s[HC]), _pack(s[HC], s[HC]))
    q = PART + (token[:, None] * SLICES + tl.program_id(0)) * 8
    tl.store(q + tl.arange(0, 8)[None, :], _pack(lo, hi), token[:, None] < T)


@triton.jit
def _gates(
    s, SCALE, BASE, norm_eps, hc_eps, D: tl.constexpr, HC: tl.constexpr
):
    """The gates of a token, a [1, 1] tensor for each branch. s is [1, N]: the
    dot products and, in the second half of the columns, the sum of squares."""
    v = _split_columns(s[None, :, :])
    r = tl.rsqrt(v[s.shape[1] // 2] / D + norm_eps) * tl.load(SCALE)
    gate = ()
    for j in tl.static_range(HC):
        g = tl.sigmoid(v[j] * r + tl.load(BASE + j)) + hc_eps
        # to_bf16 wants NaNs without low bits; those of fp32 inputs may have
        # some.
        g = tl.where(g == g, g, float("nan"))
        gate += (tl.reshape(g, (1, 1)),)
    return gate


@triton.jit
def _gather(X, PART, SCALE, BASE, Y, norm_eps, hc_eps, META: tl.constexpr):
    """Gates from the slices' sums, then the gated sum of the branches for a
    slice of one token's output."""
    HC: tl.constexpr = META[0]
    D: tl.constexpr = META[1]
    TILES: tl.constexpr = META[2]
    SLICES: tl.constexpr = META[3]
    MASKED: tl.constexpr = META[4]
    H: tl.constexpr = D // HC
    lane = tl.arange(0, 64)[:, None]
    col = lane * 8 + tl.arange(0, 8)[None, :] + tl.program_id(0) * TILES * 512
    token = tl.program_id(1)
    xs = ()
    for k in tl.static_range(TILES):
        c = col + k * 512
        for j in tl.static_range(HC):
            p = X + token * D + j * H + c
            if MASKED:
                xs += (tl.load(p, c < H, other=0.0),)
            else:
                xs += (tl.load(p),)
    p = PART + (token * SLICES + lane) * 8 + tl.arange(0, 8)[None, :]
    part = tl.load(p, lane < SLICES, other=0.0)
    s = tl.sum(part, 0)[None, :]
    gate = _gates(s, SCALE, BASE, norm_eps, hc_eps, D, HC)
    for k in tl.static_range(TILES):
        c = col + k * 512
        y = xs[k * HC].to(tl.float32) * gate[0]
        for j in tl.static_range(1, HC):
            y = tl.math.fma(xs[k * HC + j].to(tl.float32), gate[j], y)
        q = Y + token * H + c
        if MASKED:
            tl.store(q, to_bf16(y), c < H, cache_modifier=".cs")
        else:
            tl.store(q, to_bf16(y), cache_modifier=".cs")


@triton.jit
def _take(
    p,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    LEFT: tl.constexpr,
    CACHE: tl.constexpr,
):
    """[L, N, C]: from each of N rows C neighboring values a lane, with zeros
    after the LEFT values that the rows still have."""
    if C == 1 and N > 1:
        # In one load a lane would take N neighbors of a row, not a value of
        # each row.
        M: tl.constexpr = N // 2
        a = _take(p, M, STRIDE, C, L, LEFT, CACHE)
        b = _take(p + M * STRIDE, M, STRIDE, C, L, LEFT, CACHE)
        ab = _pack(tl.reshape(a, (L, M)), tl.reshape(b, (L, M)))
        return tl.reshape(ab, (L, N, 1))
    else:
        row = tl.arange(0, N)[None, :, None] * STRIDE
        at = tl.arange(0, L)[:, None, None] * C
        at += tl.arange(0, C)[None, None, :]
        if LEFT < C * L:
            return tl.load(
                p + row + at, at < LEFT, other=0.0, cache_modifier=CACHE
            )
        else:
            return tl.load(p + row + at, cache_modifier=CACHE)


@triton.jit
def _pairs(v):
    """[L, N, C] -> [L, N, 2] tensors; single columns get zeros beside
    them."""
    L: tl.constexpr = v.shape[0]
    N: tl.constexpr = v.shape[1]
    C: tl.constexpr = v.shape[2]
    if C == 1:
        u = tl.reshape(v, (L, N))
        return (tl.join(u, tl.zeros_like(u)),)
    elif C == 2:
        return (v,)
    else:
        u = tl.permute(tl.reshape(v, (L, N, 2, C // 2)), (0, 1, 3, 2))
        a, b = tl.split(u)
        return _pairs(a) + _pairs(b)


@triton.jit
def _put(
    p, xs, first: tl.constexpr, gate, HC: tl.constexpr, LEFT: tl.constexpr
):
    """Store the gated sum of the branches' parts, xs[first] and on."""
    L: tl.constexpr = xs[first].shape[0]
    C: tl.constexpr = xs[first].shape[2]
    y = tl.reshape(xs[first], (L, C)).to(tl.float32) * gate[0]
    for j in tl.static_range(1, HC):
        x = tl.reshape(xs[first + j], (L, C)).to(tl.float32)
        y = tl.math.fma(x, gate[j], y)
    at = tl.arange(0, L)[:, None] * C + tl.arange(0, C)[None, :]
    if LEFT < C * L:
        tl.store(p + at, to_bf16(y), at < LEFT)
    else:
        tl.store(p + at, to_bf16(y))


@triton.jit
def _fused(
    X,
    FN,
    SCALE,
    BASE,
    Y,
    norm_eps,
    hc_eps,
    META: tl.constexpr,
    PARTS: tl.constexpr,
):
    """One token, whose row stays in registers from the sums to the output.

    PARTS are the (first column, columns a lane) of the pieces of a branch.
    All but a last piece of single columns fill the lanes, as a load takes its
    time for masked lanes too.
    """
    HC: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    L: tl.constexpr = META[2]
    D: tl.constexpr = HC * H
    K: tl.constexpr = len(PARTS)
    token = tl.program_id(0)
    xs = ()
    for k in tl.static_range(K):
        for j in tl.static_range(HC):
            p = X + token * D + j * H + PARTS[k][0]
            xs += (_take(p, 1, 0, PARTS[k][1], L, H - PARTS[k][0], ".cg"),)
    dots = tl.zeros((L, HC, 2), tl.float32)
    squares = tl.zeros((L, 1, 2), tl.float32)
    for k in tl.static_range(K):
        for j in tl.static_range(HC):
            # With a load for each row of hc_fn the kernel is no faster, but
            # takes up to 8 seconds to compile instead of 3.
            p = FN + j * H + PARTS[k][0]
            fn = _take(p, HC, D, PARTS[k][1], L, H - PARTS[k][0], "")
            fn = _pairs(fn)
            x = _pairs(xs[k * HC + j].to(tl.float32))
            for q in tl.static_range((PARTS[k][1] + 1) // 2):
                dots = tl.math.fma(x[q], fn[q], dots)
                squares = tl.math.fma(x[q], x[q], squares)
    # Add up inside the lanes, then cross them once for all sums.
    a, b = tl.split(dots)
    c, d = tl.split(squares)
    square = c + d
    for _i in tl.static_range(HC // 2):  # to HC columns
        square = _pack(square, square)
    s = tl.sum(_pack(a + b, square), 0)[None, :]
    gate = _gates(s, SCALE, BASE, norm_eps, hc_eps, D, HC)
    for k in tl.static_range(K):
        p = Y + token * H + PARTS[k][0]
        _put(p, xs, k * HC, gate, HC, H - PARTS[k][0])


def _launch_fused(args, t, hc, h, warps, parts):
    x, y, fn, scale, base, norm_eps, hc_eps = args
    _fused.run(
        x,
        fn,
        scale,
        base,
        y,
        float(norm_eps),
        float(hc_eps),
        (hc, h, 64 * warps),
        parts,
        grid=(t,),
        warmup=False,
        num_warps=warps,
    )


def _parts(h, lanes):
    """PARTS of a branch of h columns."""
    parts, at = [], 0
    while at < h:
        rest = (h - at) // lanes
        c = 4 if rest >= 4 else 2 if rest >= 2 else 1
        parts.append((at, c))
        at += c * lanes
    return tuple(parts)


# By the number of branches, and by how many programs share a CU of an MI308X
# (one with up to 80 tokens, two, or more): the longest flat rows that _fused
# takes with 1, 2, 4 and 8 waves. A repeated length leaves out a number of
# waves. From sweeps, as the limits in _fused_config.
_LONGEST = {
    2: (
        (2048, 2048, 10752, 20480),
        (2048, 2048, 11776, 17408),
        (3072, 4096, 11776, 13312),
    ),
    4: (
        (2048, 3072, 7680, 10240),
        (4608, 4608, 9216, 9216),
        (5632, 6656, 6656, 6656),
    ),
}


@functools.lru_cache(maxsize=4096)
def _fused_config(t, hc, h):
    """(waves per program, PARTS) of _fused, or None where the two kernels are
    faster."""
    d = hc * h
    share = min((t + 79) // 80, 3)
    if share == 3 and h > 256:
        # Many tokens make sharing the reads of hc_fn worth a second launch.
        reads = hc * d
        most = 9 if reads <= 3072 else 5 if reads <= 5120 else 3
        if t * d > most << 20:
            return None
    for warps, longest in zip((1, 2, 4, 8), _LONGEST[hc][share - 1]):
        if d <= longest:
            return warps, _parts(h, 64 * warps)
    return None


def _launch(args, t, hc, h, tokens, slice_tiles, gather_tiles):
    x, y, fn, scale, base, norm_eps, hc_eps = args
    d = hc * h
    slices = (d // 512 + slice_tiles - 1) // slice_tiles
    part = torch.empty((t, slices, 8), dtype=torch.float32, device=x.device)
    _mix.run(
        x,
        fn,
        part,
        t,
        (hc, d, tokens, slice_tiles * 512, slices),
        grid=(slices, (t + tokens - 1) // tokens),
        warmup=False,
        num_warps=1,
    )
    width = gather_tiles * 512
    _gather.run(
        x,
        part,
        scale,
        base,
        y,
        float(norm_eps),
        float(hc_eps),
        (hc, d, gather_tiles, slices, h % width != 0),
        grid=((h + width - 1) // width, t),
        warmup=False,
        num_warps=1,
    )


def _near(n, want, least, most):
    """The size nearest to want of equal parts of n, between want / 2 and
    3 / 2 want; if there is none, a size that leaves a shorter last part."""
    even = [
        k
        for k in range(
            max(least, (want + 1) // 2), min(most, want * 3 // 2) + 1
        )
        if n % k == 0
    ]
    if even:
        return min(even, key=lambda k: (abs(k - want), -k))
    return -(-n // -(-n // max(want, least)))


@functools.lru_cache(maxsize=4096)
def _config(t, hc, h):
    """(tokens per program and 512-element tiles per slice of _mix, tiles per
    slice of _gather). A simple rule close to the fastest choices in sweeps on
    an MI308X."""
    tiles = hc * h // 512
    work = t * tiles
    if work < 12 << 10:
        tokens = 1 if work < 1 << 10 else 2 if work < 6 << 10 else 4
        want = 1 if tokens == 4 else 2
    else:
        tokens = 8
        want = min(7, work // 4800 + 1)
    # _gather sums at most 64 slices.
    slice_tiles = _near(tiles, want, (tiles + 63) // 64, tiles)
    row = (h + 511) // 512
    most = 28 // hc
    gather_tiles = _near(row, min(most, -(-t * row // 320)), 1, most)
    return tokens, slice_tiles, gather_tiles


def _run(args, t, hc, h):
    fused = _fused_config(t, hc, h)
    if fused:
        _launch_fused(args, t, hc, h, *fused)
    else:
        _launch(args, t, hc, h, *_config(t, hc, h))


def hc_head(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps):
    t, hc, h = x.shape
    d = hc * h
    if (
        hc not in (2, 4)
        or d % 512
        or x.dtype != torch.bfloat16
        or not all(
            v.dtype == torch.float32 and v.is_contiguous()
            for v in (hc_fn, hc_scale, hc_base)
        )
        or not x.is_contiguous()
        or hc_fn.shape != (hc, d)
        or hc_scale.numel() != 1
        or hc_base.numel() != hc
        or not 0 < d <= 1 << 27
        or t == 0
        # Where these do not start at a multiple of 16 bytes, _fused can take
        # minutes to compile and then run hundreds of times slower.
        or (x.data_ptr() | hc_fn.data_ptr()) % 16
    ):
        return _generic(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps)
    y = torch.empty((t, h), dtype=x.dtype, device=x.device)
    # Chunks of up to 256 MB, so that _gather still finds x in the last-level
    # cache after _mix has read it, and of up to 65536 tokens, which fit a grid
    # axis of _gather and of _fused.
    chunk = min(max(8, 1 << ((1 << 27) // d).bit_length() - 1), 1 << 16)
    args = (x, y, hc_fn, hc_scale, hc_base, norm_eps, hc_eps)
    if t <= chunk:
        _run(args, t, hc, h)
        return y
    for i in range(0, t, chunk):
        n = min(chunk, t - i)
        _run((x[i : i + n], y[i : i + n], *args[2:]), n, hc, h)
    return y


__all__ = ["hc_head"]

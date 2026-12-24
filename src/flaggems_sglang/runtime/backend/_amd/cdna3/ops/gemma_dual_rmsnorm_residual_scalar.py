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

"""gemma_dual_rmsnorm_residual_scalar for CDNA3 (gfx942).

The AMD op gives each row one program over a block padded to the next power
of two, with 4 warps (1 for 1024-wide rows from 1024 rows on, 16 for rows
wider than 4096), and for 4096-wide rows from 2048 rows on asks for 8 waves
per SIMD, which caps its registers so that it spills. Here a row takes 1-8
waves and a program 1-4 rows, by width and row count.

bf16 rows of 4096 or 8192 elements run _join_kernel. It sums the squares of
both inputs in one reduction, reads the first two weights with the inputs,
and from 640 rows on gives two rows of a program one read of the weights.
Other rows run _dual_kernel, which holds a row as power-of-two pieces without
padding (see _rows) and loads the residual with the inputs where the
registers allow. With every tensor but the fp32 scalar in bf16, the output is
rounded without Triton's NaN select (see _bf16). The arithmetic order and the
disabled FP fusion match the AMD op.

On 4096 rows it runs 2.15x (4096 wide, 116.4 to 54.1 us), 1.45x (8192 wide)
and 1.14x (1024 wide) faster, 1.10-1.31x on 512 rows, and 1.12-1.14x on 1 to
64 rows of 8192. The AMD op runs for fewer than 256 rows of other widths,
where the launch dominates, and for inputs the contiguous path does not cover.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._amd.ops.gemma_dual_rmsnorm_residual_scalar import (  # noqa: E501
    gemma_dual_rmsnorm_residual_scalar as _amd,
)

from ._rows import (
    load_cols,
    load_pieces,
    load_rows,
    narrow_rows,
    pieces,
    plan,
    store_rows,
    sum_squares,
)

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(do_not_specialize=["M"])
def _dual_kernel(X1, W1, X2, W2, W3, RES, SC, OUT, M, META: tl.constexpr):
    D: tl.constexpr = META[0]
    E1: tl.constexpr = META[1]
    E2: tl.constexpr = META[2]
    E3: tl.constexpr = META[3]
    R: tl.constexpr = META[4]
    P0: tl.constexpr = META[5]
    P1: tl.constexpr = META[6]
    P2: tl.constexpr = META[7]
    FOLD: tl.constexpr = META[8]
    FULL: tl.constexpr = META[9]
    BF16: tl.constexpr = META[10]
    EARLY: tl.constexpr = META[11]
    rows = tl.program_id(0) * R + tl.arange(0, R)
    rmask = rows < M
    a0, a1, a2 = load_pieces(X1, rows, rmask, P0, P1, P2, D, D, FULL, ".cg")
    b0, b1, b2 = load_pieces(X2, rows, rmask, P0, P1, P2, D, D, FULL, ".cg")
    if EARLY:
        e0, e1, e2 = load_pieces(
            RES, rows, rmask, P0, P1, P2, D, D, FULL, ".cg"
        )
    q1 = tl.rsqrt(sum_squares(a0, a1, a2, P1, P2, FOLD) / D + E1)[:, None]
    q2 = tl.rsqrt(sum_squares(b0, b1, b2, P1, P2, FOLD) / D + E2)[:, None]
    c0 = a0 * q1 * load_cols(W1, 0, P0, D) + b0 * q2 * load_cols(W2, 0, P0, D)
    c1 = c0
    c2 = c0
    if P1 > 0:
        c1 = a1 * q1 * load_cols(W1, P0, P1, D)
        c1 += b1 * q2 * load_cols(W2, P0, P1, D)
    if P2 > 0:
        c2 = a2 * q1 * load_cols(W1, P0 + P1, P2, D)
        c2 += b2 * q2 * load_cols(W2, P0 + P1, P2, D)
    q3 = tl.rsqrt(sum_squares(c0, c1, c2, P1, P2, FOLD) / D + E3)[:, None]
    sc = tl.load(SC).to(tl.float32)
    if BF16:
        # Every NaN must have zero low bits for the bf16 rounding (see _bf16).
        sc = tl.where(sc == sc, sc, float("nan"))
    if not EARLY:
        e0 = load_rows(RES, rows, rmask, 0, P0, D, D, FULL, ".cg")
    y0 = (c0 * q3 * load_cols(W3, 0, P0, D) + e0) * sc
    store_rows(OUT, rows, rmask, y0, 0, P0, D, D, FULL, BF16, ".cs")
    if P1 > 0:
        if not EARLY:
            e1 = load_rows(RES, rows, rmask, P0, P1, D, D, FULL, ".cg")
        y1 = (c1 * q3 * load_cols(W3, P0, P1, D) + e1) * sc
        store_rows(OUT, rows, rmask, y1, P0, P1, D, D, FULL, BF16, ".cs")
    if P2 > 0:
        o = P0 + P1
        if not EARLY:
            e2 = load_rows(RES, rows, rmask, o, P2, D, D, FULL, ".cg")
        y2 = (c2 * q3 * load_cols(W3, o, P2, D) + e2) * sc
        store_rows(OUT, rows, rmask, y2, o, P2, D, D, FULL, BF16, ".cs")


@triton.jit
def _scalar(SC):
    sc = tl.load(SC).to(tl.float32)
    # Every NaN must have zero low bits for the bf16 rounding (see _bf16).
    return tl.where(sc == sc, sc, float("nan"))


@triton.jit
def _partial(x, W: tl.constexpr):
    # A lane holds two 16-byte fragments of the row, 4096 apart, and a wave
    # 512 columns of each, so these sums stay within the wave.
    f = tl.sum(tl.reshape(x * x, (1, 2, W, 512)), 1)
    return tl.sum(f, 2)


@triton.jit(do_not_specialize=["M"])
def _join_kernel(X1, W1, X2, W2, W3, RES, SC, OUT, M, META: tl.constexpr):
    D: tl.constexpr = META[0]
    E1: tl.constexpr = META[1]
    E2: tl.constexpr = META[2]
    E3: tl.constexpr = META[3]
    R: tl.constexpr = META[4]
    W: tl.constexpr = META[5]
    FULL: tl.constexpr = META[6]
    REP: tl.constexpr = META[7]
    LATE: tl.constexpr = META[8]
    rows = tl.program_id(0) * R + tl.arange(0, R)
    rmask = rows < M
    # Past the last row, a partial block rereads it; only its stores are masked.
    if FULL:
        src = rows
    else:
        src = tl.minimum(rows, M - 1)
    a = load_rows(X1, src, rmask, 0, D, D, D, True, ".cg")
    b = load_rows(X2, src, rmask, 0, D, D, D, True, ".cg")
    if REP:
        e = load_rows(RES, src, rmask, 0, D, D, D, True, ".cg")
    w1 = load_cols(W1, 0, D, D)
    w2 = load_cols(W2, 0, D, D)
    if REP:
        w3 = load_cols(W3, 0, D, D)
        sc = _scalar(SC)
        u = tl.join(_partial(a, W), _partial(b, W))
        # An index naming every wave leaves a copy of all the per-wave sums
        # in each wave, which then finishes them without another exchange.
        i = tl.full((1, 1, 2), 0, tl.int32) + tl.arange(0, W)[None, :, None]
        s, t = tl.split(tl.sum(tl.gather(u, i, axis=1), 1))
    else:
        s, t = tl.split(tl.sum(tl.join(a * a, b * b), 1))
        w3 = load_cols(W3, 0, D, D)
        if not LATE:
            e = load_rows(RES, src, rmask, 0, D, D, D, True, ".cg")
        sc = _scalar(SC)
    c = (
        a * tl.rsqrt(s / D + E1)[:, None] * w1
        + b * tl.rsqrt(t / D + E2)[:, None] * w2
    )
    if REP:
        j = tl.full((1, 1), 0, tl.int32) + tl.arange(0, W)[None, :]
        ss = tl.sum(tl.gather(_partial(c, W), j, axis=1), 1)
    else:
        ss = tl.sum(c * c, 1)
    if LATE:
        e = load_rows(RES, src, rmask, 0, D, D, D, True, ".cg")
    y = (c * tl.rsqrt(ss / D + E3)[:, None] * w3 + e) * sc
    store_rows(OUT, rows, rmask, y, 0, D, D, D, FULL, True, ".cs")


def _join(args, out, eps, m, d):
    # One 8192-wide row per program reads the residual last (late).
    r, warps, rep, late = 1, d // 1024, False, d == 8192
    if m >= 640:
        r, late = 2, False
    elif m <= 96:  # 8192 wide: every wave finishes the sums itself
        rep, late = True, False
    elif m < 224:  # 8192 wide
        warps, late = 4, False
    meta = (d, *map(float, eps), r, warps, m % r == 0, rep, late)
    return _join_kernel[((m + r - 1) // r,)](
        *args, out, m, meta, num_warps=warps, enable_fp_fusion=False
    )


def _config(m, d, size):
    row = d * size
    if row <= 1536:
        r, w, early = narrow_rows(row), 1, row > 1024
    elif row <= 2048:
        r, w, early = 1, 1, False
    elif row >= 32768:
        r, w, early = 2, 8, False
    elif row > 16384:
        r, w, early = 1, 8, True
    elif m < 4096:
        r, w, early = (1, 4, True) if row <= 8192 else (1, 8, False)
    elif row <= 6144:
        r, w, early = 2, 2, False
    elif row <= 8192:
        r, w, early = 2, 4, True
    else:
        r, w, early = (1, 2, True) if row <= 14336 else (2, 8, False)
    # Three reductions per row: pieces fold or share one wave. When plan()
    # changes rows or warps, the residual is loaded early.
    r, w, single, changed = plan(d, r, w, size, 64, exact_waves=1)
    return r, w, early or changed, single


def _launch(args, out, eps, m, d, r, warps, early=False, single=False):
    x1, w1, x2, w2, w3, res, sc = args
    e1, e2, e3 = eps
    dt = x1.dtype
    bf16 = bool(
        dt == torch.bfloat16
        and w1.dtype == w2.dtype == w3.dtype == dt
        and e1 == e1
        and e2 == e2
        and e3 == e3
    )
    p = pieces(d, warps, x1.element_size(), single)
    meta = (
        d,
        float(e1),
        float(e2),
        float(e3),
        r,
        *p,
        m % r == 0,
        bf16,
        early,
    )
    return _dual_kernel[((m + r - 1) // r,)](
        x1,
        w1,
        x2,
        w2,
        w3,
        res,
        sc,
        out,
        m,
        meta,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def gemma_dual_rmsnorm_residual_scalar(
    x1,
    weight1,
    x2,
    weight2,
    weight3,
    residual,
    scalar,
    eps1,
    eps2,
    eps3,
):
    args = (x1, weight1, x2, weight2, weight3, residual, scalar)
    eps = (eps1, eps2, eps3)
    shape = x1.shape
    if len(shape) != 2:
        return _amd(*args, *eps)
    m, d = shape
    if not m or (m < 256 and d != 8192):
        return _amd(*args, *eps)
    dt = x1.dtype
    if not (
        256 <= d <= 16384
        and dt in _DTYPES
        and x2.dtype == dt
        and residual.dtype == dt
        and x2.shape == shape
        and residual.shape == shape
        and weight1.shape == weight2.shape == weight3.shape == (d,)
        and x1.is_contiguous()
        and x2.is_contiguous()
        and residual.is_contiguous()
        and weight1.is_contiguous()
        and weight2.is_contiguous()
        and weight3.is_contiguous()
        and m * d < 1 << 31
    ):
        return _amd(*args, *eps)
    join = (
        d in (4096, 8192)
        and dt == weight1.dtype == weight2.dtype == weight3.dtype
        and dt == torch.bfloat16
        and eps1 == eps1
        and eps2 == eps2
        and eps3 == eps3
    )
    if m < 256 and not join:
        return _amd(*args, *eps)
    out = torch.empty_like(x1)
    if join:
        _join(args, out, eps, m, d)
    else:
        r, warps, early, single = _config(m, d, x1.element_size())
        _launch(args, out, eps, m, d, r, warps, early, single)
    return out


__all__ = ["gemma_dual_rmsnorm_residual_scalar"]

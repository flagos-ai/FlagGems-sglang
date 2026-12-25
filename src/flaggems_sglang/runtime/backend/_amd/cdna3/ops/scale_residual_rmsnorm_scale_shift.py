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

"""scale_residual_rmsnorm_scale_shift for CDNA3 (gfx942)."""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.scale_residual_rmsnorm_scale_shift import (
    scale_residual_rmsnorm_scale_shift as _generic,
)

from ._bf16 import (
    fast_round,
    fast_round_product,
    high_half,
    round_to_bf16,
    to_bf16,
)
from ._tiles import divide, load_row, store_tile, sum_row, sum_squares, tiling


@triton.jit
def _exact_row(
    RESIDUAL,
    UPDATE,
    GATE,
    WEIGHT,
    SCALE,
    SHIFT,
    Y,
    OUT,
    D: tl.constexpr,
    EPS: tl.constexpr,
):
    """Write a row again with the exact rounding, a small block at a time.

    Run-time loops keep the registers of this rarely taken path below those of
    the main one, whose waves per SIMD they would otherwise limit.
    """
    B: tl.constexpr = 512
    tl.debug_barrier()  # the first stores of the row land before these
    acc = tl.zeros((B,), tl.float32)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        m = c < D
        g = tl.load(GATE + c, m, other=0.0).to(tl.float32)
        u = tl.load(UPDATE + c, m, other=0.0).to(tl.float32)
        r = tl.load(RESIDUAL + c, m, other=0.0).to(tl.float32)
        r = round_to_bf16(r + round_to_bf16(g * u))
        tl.store(OUT + c, high_half(r), m)
        acc += r * r
    inv = tl.rsqrt(tl.sum(acc) / D + EPS)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        m = c < D
        r = tl.load(OUT + c, m, other=0.0).to(tl.float32)
        w = tl.load(WEIGHT + c, m, other=0.0).to(tl.float32)
        s = tl.load(SCALE + c, m, other=0.0).to(tl.float32)
        h = tl.load(SHIFT + c, m, other=0.0).to(tl.float32)
        y = round_to_bf16(r * inv * w) * round_to_bf16(1.0 + s)
        tl.store(Y + c, to_bf16(round_to_bf16(y) + h), m)


@triton.jit(do_not_specialize=["S"])
def _kernel(
    RESIDUAL,
    UPDATE,
    GATE,
    WEIGHT,
    SCALE,
    SHIFT,
    Y,
    OUT,
    S,
    T: tl.constexpr,
    META: tl.constexpr,
):
    EPS: tl.constexpr = META[0]
    N: tl.constexpr = META[1]
    FULL: tl.constexpr = META[2]
    D: tl.constexpr = T[0]
    TILES: tl.constexpr = T[4]
    b = tl.program_id(1)
    shared = b * D
    first = tl.program_id(0) * N
    rows = first + tl.arange(0, N)
    # A partial last block rereads the last row and masks only its stores.
    if FULL:
        src = rows
        live = None
    else:
        src = tl.minimum(rows, S - 1)
        live = (rows < S)[None, :, None]
    at = ((b * S + src) * D)[None, :, None]
    to = ((b * S + rows) * D)[None, :, None]
    residual = load_row(RESIDUAL + at, T, ".cg")
    update = load_row(UPDATE + at, T, ".cg")
    gate = load_row(GATE + shared, T, "")
    weight = load_row(WEIGHT, T, "")
    scale = load_row(SCALE + shared, T, "")
    shift = load_row(SHIFT + shared, T, "")
    res = ()
    for k in tl.static_range(TILES):
        u = update[k].to(tl.float32)
        u = fast_round_product(u, gate[k].to(tl.float32))
        r = fast_round(residual[k].to(tl.float32) + u)
        store_tile(OUT + to, high_half(r), live, k, T)
        res += (r,)
    inv = tl.rsqrt(divide(sum_squares(res, T), D) + EPS)[None, :, None]
    ys = ()
    for k in tl.static_range(TILES):
        f = fast_round(1.0 + scale[k].to(tl.float32))
        y = fast_round(res[k] * inv * weight[k].to(tl.float32))
        y = fast_round_product(y, f)
        y = fast_round(y + shift[k].to(tl.float32))
        store_tile(Y + to, high_half(y), live, k, T)
        ys += (y,)
    # A value outside fast_round's range leaves an infinity or a NaN in y, that
    # of a residual through the row's sum of squares. Write such rows again.
    good = tl.abs(sum_row(ys, T)) < float("inf")
    if tl.sum(good.to(tl.int32)) < N:
        for i in range(N):
            row = first + i
            bad = tl.sum((~good & (tl.arange(0, N) == i)).to(tl.int32))
            if (bad > 0) & (row < S):
                j = (b * S + row) * D
                _exact_row(
                    RESIDUAL + j,
                    UPDATE + j,
                    GATE + shared,
                    WEIGHT,
                    SCALE + shared,
                    SHIFT + shared,
                    Y + j,
                    OUT + j,
                    D,
                    EPS,
                )


def _launch(args, y, out, eps, b, s, d, rows, warps):
    _kernel.run(
        *args,
        y,
        out,
        s,
        tiling(d, warps),
        (float(eps), rows, s % rows == 0),
        grid=((s + rows - 1) // rows, b),
        warmup=False,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def _config(b, s, d):
    """(rows per program, waves per program).

    A simple rule close to the fastest choices in sweeps on an MI308X. The rows
    of a program share a batch, so a short s can leave some of them empty.
    Widths that are no multiples of 8 run here too, unlike in the other ops of
    _tiles.py: the generic op is usually slower still.
    """
    if b * s < 256:
        return 1, 4
    if d <= 1536:
        return min(s, 2), 1
    if b * s >= 4096 and d <= 8192 and (s % 4 == 0 or s >= 32):
        return 4, 4
    return min(s, 2), 4


def scale_residual_rmsnorm_scale_shift(
    residual, update, gate, weight, scale, shift, eps
):
    args = (residual, update, gate, weight, scale, shift)
    b, s, d = residual.shape
    if (
        b * s == 0
        or b > 65536  # the limit of the grid's second axis
        or not 32 <= d <= 16384
        or b * s * d >= 1 << 31
        or not all(
            t.dtype == torch.bfloat16 and t.is_contiguous() for t in args
        )
        or not eps == eps
    ):
        return _generic(*args, eps)
    y, out = torch.empty_like(residual), torch.empty_like(residual)
    _launch(args, y, out, eps, b, s, d, *_config(b, s, d))
    return y, out


__all__ = ["scale_residual_rmsnorm_scale_shift"]

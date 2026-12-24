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

"""rmsnorm_scale for CDNA3 (gfx942).

On HIP the generic op gives each row 8 warps (2 for 2048-wide rows from 1024
to 8191 rows) over a block padded to the next power of two, and rounds to
bf16 three times in software (the normalized row, its product with the
weight and the scaled output). Here one wave takes a row of up to 6 KB (up
to four rows when they are 1.5 KB or less), two waves up to 14 KB and four
beyond, the row is held as power-of-two pieces without padding (see _rows),
and all three roundings skip Triton's NaN select when ``eps`` is not a NaN
(the tensors are always bf16; see _bf16). The roundings and the disabled FP
fusion match the generic op. On 8192 rows it runs 1.88x (2048 wide, 75.0 to
39.8 us) and 1.58x (4096 wide) faster, and 1.17-1.27x on 1024 rows. Below
512 rows, where the launch dominates, and for non-contiguous inputs, the
generic op runs.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.rmsnorm_scale import rmsnorm_scale as _generic

from ._bf16 import round_to_bf16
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


@triton.jit
def _scaled(x, inv, w, s, LEAN: tl.constexpr):
    if LEAN:
        n = round_to_bf16(x * inv)
        z = round_to_bf16(n * w)
    else:
        n = (x * inv).to(tl.bfloat16).to(tl.float32)
        z = (n * w).to(tl.bfloat16).to(tl.float32)
    return z * s


@triton.jit(do_not_specialize=["M"])
def _rmsnorm_scale_kernel(X, W, S, Y, M, META: tl.constexpr):
    D: tl.constexpr = META[0]
    EPS: tl.constexpr = META[1]
    REP: tl.constexpr = META[2]
    R: tl.constexpr = META[3]
    P0: tl.constexpr = META[4]
    P1: tl.constexpr = META[5]
    P2: tl.constexpr = META[6]
    FOLD: tl.constexpr = META[7]
    FULL: tl.constexpr = META[8]
    LEAN: tl.constexpr = META[9]
    rows = tl.program_id(0) * R + tl.arange(0, R)
    rmask = rows < M
    srows = rows // REP
    x0, x1, x2 = load_pieces(X, rows, rmask, P0, P1, P2, D, D, FULL, ".cg")
    inv = tl.rsqrt(sum_squares(x0, x1, x2, P1, P2, FOLD) / D + EPS)[:, None]
    s0 = load_rows(S, srows, rmask, 0, P0, D, D, FULL, ".cg")
    y0 = _scaled(x0, inv, load_cols(W, 0, P0, D), s0, LEAN)
    store_rows(Y, rows, rmask, y0, 0, P0, D, D, FULL, LEAN, ".cs")
    if P1 > 0:
        s1 = load_rows(S, srows, rmask, P0, P1, D, D, FULL, ".cg")
        y1 = _scaled(x1, inv, load_cols(W, P0, P1, D), s1, LEAN)
        store_rows(Y, rows, rmask, y1, P0, P1, D, D, FULL, LEAN, ".cs")
    if P2 > 0:
        o = P0 + P1
        s2 = load_rows(S, srows, rmask, o, P2, D, D, FULL, ".cg")
        y2 = _scaled(x2, inv, load_cols(W, o, P2, D), s2, LEAN)
        store_rows(Y, rows, rmask, y2, o, P2, D, D, FULL, LEAN, ".cs")


def _config(m, d):
    row = 2 * d
    if row <= 1536:
        r, w = narrow_rows(row), 1
    else:
        r, w = 1, (1 if row <= 6144 else 2 if row <= 14336 else 4)
    r, w, single, _ = plan(d, r, w, 2, 96, any_waves=2)
    return r, w, single


def _launch(x, weight, scale, y, eps, m, d, rep, r, warps, single=False):
    p = pieces(d, warps, 2, single)
    lean = bool(eps == eps)
    meta = (
        d,
        float(eps),
        rep,
        r,
        *p,
        m % r == 0,
        lean,
    )
    return _rmsnorm_scale_kernel[((m + r - 1) // r,)](
        x, weight, scale, y, m, meta, num_warps=warps, enable_fp_fusion=False
    )


def rmsnorm_scale(x, weight, scale, eps):
    xs, ss = x.shape, scale.shape
    d = xs[-1] if xs else 0
    n = x.numel()
    if not (
        256 <= d <= 8192 and 512 * d <= n < 1 << 31 and ss and ss[-1] == d
    ):
        return _generic(x, weight, scale, eps)
    if not (
        x.dtype == weight.dtype == scale.dtype == torch.bfloat16
        and weight.shape == (d,)
        and weight.is_contiguous()
        and x.is_contiguous()
        and scale.is_contiguous()
        and x.device == weight.device == scale.device
    ):
        return _generic(x, weight, scale, eps)
    m, sm = n // d, scale.numel() // d
    if sm == 0 or m % sm:
        return _generic(x, weight, scale, eps)
    y = torch.empty_like(x)
    r, warps, single = _config(m, d)
    _launch(x, weight, scale, y, eps, m, d, m // sm, r, warps, single)
    return y


__all__ = ["rmsnorm_scale"]

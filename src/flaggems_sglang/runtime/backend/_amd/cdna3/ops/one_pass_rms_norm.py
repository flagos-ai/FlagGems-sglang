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

"""one_pass_rms_norm for CDNA3 (gfx942).

The generic launch gives a program one row (two for 1024-4095 rows of a
4096-wide block) on 4-8 warps over a block padded to the next power of two,
so a 1536- or 3072-wide bf16 row pads a quarter of the block. Here a program
takes 1-4 rows on 1-8 waves by row size and count: rows up to 1.5 KB go
several to a wave, wider rows take one to four waves each. The row is held
as power-of-two pieces without padding (see _rows), loads and stores are
non-temporal, and with bf16 input and weight the output is rounded without
Triton's NaN select (see _bf16). On [16384, 1536] and [16384, 3072] bf16 it
runs 3.0x (115.7 to 37.9 us, the memory floor) and 2.1x faster, 1024 rows
gain 1.25-1.28x, and up to 64 rows stay at the launch floor. Rows narrower
than 256 elements or wider than 32 KB, and tensors of 2^31 elements or
more, keep the generic op.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.one_pass_rms_norm import one_pass_rms_norm as _generic

from ._rows import (
    load_cols,
    load_pieces,
    narrow_rows,
    pieces,
    plan,
    store_rows,
    sum_squares,
)


@triton.jit(do_not_specialize=["M"])
def _rms_norm_kernel(X, W, Y, M, META: tl.constexpr):
    D: tl.constexpr = META[0]
    EPS: tl.constexpr = META[1]
    R: tl.constexpr = META[2]
    P0: tl.constexpr = META[3]
    P1: tl.constexpr = META[4]
    P2: tl.constexpr = META[5]
    FOLD: tl.constexpr = META[6]
    FULL: tl.constexpr = META[7]
    BF16: tl.constexpr = META[8]
    rows = tl.program_id(0) * R + tl.arange(0, R)
    rmask = rows < M
    x0, x1, x2 = load_pieces(X, rows, rmask, P0, P1, P2, D, D, FULL, ".cg")
    inv = tl.rsqrt(sum_squares(x0, x1, x2, P1, P2, FOLD) / D + EPS)[:, None]
    y0 = x0 * inv * load_cols(W, 0, P0, D)
    store_rows(Y, rows, rmask, y0, 0, P0, D, D, FULL, BF16, ".cs")
    if P1 > 0:
        y1 = x1 * inv * load_cols(W, P0, P1, D)
        store_rows(Y, rows, rmask, y1, P0, P1, D, D, FULL, BF16, ".cs")
    if P2 > 0:
        y2 = x2 * inv * load_cols(W, P0 + P1, P2, D)
        store_rows(Y, rows, rmask, y2, P0 + P1, P2, D, D, FULL, BF16, ".cs")


def _config(m, d, size):
    row = d * size
    if row <= 1536:
        r, w = narrow_rows(row), 1
    elif row <= 3072:
        r, w = 1, 1
    elif row <= 6144:
        r, w = (2, 2) if m >= 4096 else (1, 1)
    elif row <= 8192:
        r, w = 2, 4
    elif row <= 14336:
        r, w = (2, 2) if m >= 2048 else (1, 2)
    else:
        r = 2 if m >= 4096 else 1
        w = 4 * r
    r, w, single, _ = plan(d, r, w, size, 128)
    return r, w, single


def _launch(x, w, out, eps, m, d, r, warps, single=False):
    bf16 = bool(
        x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and eps == eps
    )
    meta = (
        d,
        float(eps),
        r,
        *pieces(d, warps, x.element_size(), single),
        m % r == 0,
        bf16,
    )
    return _rms_norm_kernel[((m + r - 1) // r,)](
        x, w, out, m, meta, num_warps=warps
    )


def one_pass_rms_norm(x, w, eps):
    d = x.shape[-1]
    if (
        d < 256
        or d * x.element_size() > 32768
        or x.numel() >= 1 << 31
        or w.numel() != d
    ):
        return _generic(x, w, eps)
    values = x.contiguous()
    weights = w.contiguous()
    out = torch.empty_like(values)
    m = values.numel() // d
    if m:
        r, warps, single = _config(m, d, values.element_size())
        _launch(values, weights, out, eps, m, d, r, warps, single)
    return out


__all__ = ["one_pass_rms_norm"]

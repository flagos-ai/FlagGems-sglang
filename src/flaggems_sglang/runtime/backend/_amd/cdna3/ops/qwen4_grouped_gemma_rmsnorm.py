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

"""qwen4_grouped_gemma_rmsnorm for CDNA3 (gfx942).

The generic op runs one program per group row with 4-8 warps (8 for groups
wider than 2048) over a block padded to the next power of two: a 2560-wide
group (10240 hidden over 4 groups) pads 37.5% of the block. Here a program
takes rows of one group, which share the weight row: two rows on 1-8 waves
by group width (up to four on one wave for groups of 1.5 KB or less, one
row on up to four waves below 256 rows). From 1024 rows on, the groups of
the same rows launch next to each other, which reads the input in order.
The group is held as power-of-two pieces without padding (see _rows), loads
and stores are non-temporal, and with a bf16 input and weight the output is
rounded without Triton's NaN select (see _bf16). The arithmetic and the
disabled FP fusion match the generic op. With 10240 hidden over 4 groups it
runs 2.6x faster on 16384 rows (571.9 to 219.2 us), 2.0x on 1024 and 1.07x
on 64. Inputs the generic op rejects, and groups narrower than 256 elements
or wider than 32 KB, go to the generic op.
"""

import numbers

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.qwen4_grouped_gemma_rmsnorm import can_use_hc_triton
from flaggems_sglang.ops.qwen4_grouped_gemma_rmsnorm import (
    qwen4_grouped_gemma_rmsnorm as _generic,
)

from ._rows import (
    load_cols,
    load_pieces,
    narrow_rows,
    pieces,
    plan,
    store_rows,
    sum_squares,
)


@triton.jit(do_not_specialize=["T"])
def _grouped_kernel(X, W, Y, T, META: tl.constexpr):
    H: tl.constexpr = META[0]
    HC: tl.constexpr = META[1]
    EPS: tl.constexpr = META[2]
    R: tl.constexpr = META[3]
    P0: tl.constexpr = META[4]
    P1: tl.constexpr = META[5]
    P2: tl.constexpr = META[6]
    FOLD: tl.constexpr = META[7]
    FULL: tl.constexpr = META[8]
    BF16: tl.constexpr = META[9]
    GROUPS_FIRST: tl.constexpr = META[10]
    if GROUPS_FIRST:
        group = tl.program_id(0) * H
        rows = tl.program_id(1) * R + tl.arange(0, R)
    else:
        rows = tl.program_id(0) * R + tl.arange(0, R)
        group = tl.program_id(1) * H
    rmask = rows < T
    X += group
    Y += group
    W += group
    x0, x1, x2 = load_pieces(
        X, rows, rmask, P0, P1, P2, H, HC * H, FULL, ".cg"
    )
    inv = tl.rsqrt(sum_squares(x0, x1, x2, P1, P2, FOLD) / H + EPS)[:, None]
    y0 = x0 * inv * (1.0 + load_cols(W, 0, P0, H))
    store_rows(Y, rows, rmask, y0, 0, P0, H, HC * H, FULL, BF16, ".cs")
    if P1 > 0:
        y1 = x1 * inv * (1.0 + load_cols(W, P0, P1, H))
        store_rows(Y, rows, rmask, y1, P0, P1, H, HC * H, FULL, BF16, ".cs")
    if P2 > 0:
        o = P0 + P1
        y2 = x2 * inv * (1.0 + load_cols(W, o, P2, H))
        store_rows(Y, rows, rmask, y2, o, P2, H, HC * H, FULL, BF16, ".cs")


def _config(t, h, size):
    row = h * size
    if t < 256:
        r, w = 1, 4
    elif row <= 1536:
        r, w = narrow_rows(row), 1
    else:
        r, w = 2, 1
        while w < 8 and row > 5120 * w:
            w *= 2
    r, w, single, _ = plan(h, r, w, size, 128)
    return r, w, single


def _launch(x, weight, out, hc, eps, t, h, r, warps, single=False):
    bf16 = bool(
        x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and eps == eps
    )
    blocks = (t + r - 1) // r
    # The second grid axis takes at most 65536 programs.
    groups_first = 1024 <= t and blocks <= 65536
    meta = (
        h,
        hc,
        float(eps),
        r,
        *pieces(h, warps, x.element_size(), single),
        t % r == 0,
        bf16,
        groups_first,
    )
    grid = (hc, blocks) if groups_first else (blocks, hc)
    return _grouped_kernel[grid](
        x, weight, out, t, meta, num_warps=warps, enable_fp_fusion=False
    )


def qwen4_grouped_gemma_rmsnorm(hidden_states, weight, hc_count, eps):
    x = hidden_states
    n = weight.numel()
    if not (
        isinstance(hc_count, numbers.Integral)
        and x.ndim >= 2
        and x.shape[-1] == n
        and 0 < hc_count <= 65536
        and n % hc_count == 0
        and eps > 0
        and 256 <= n // hc_count
        and n // hc_count * x.element_size() <= 32768
        and x.numel() < 1 << 31
        and can_use_hc_triton(x, weight)
    ):
        return _generic(hidden_states, weight, hc_count, eps)
    out = torch.empty_like(x)
    t = x.numel() // n
    if t:
        hc = int(hc_count)
        h = n // hc
        r, warps, single = _config(t, h, x.element_size())
        _launch(x, weight, out, hc, eps, t, h, r, warps, single)
    return out


__all__ = ["qwen4_grouped_gemma_rmsnorm"]

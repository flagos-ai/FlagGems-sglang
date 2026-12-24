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

"""fused_eh_norm for CDNA3 (gfx942).

The generic op runs one program per row and tensor with 4 warps (16 up to 32
rows) over a block padded to the next power of two, so a 7168-wide row pads
1024 elements. Here a program takes 1-4 rows on 1-8 waves by width and row
count, and both tensors of the same rows launch next to each other, which
writes the output in order. The row is held as power-of-two pieces without
padding (see _rows), loads and stores are non-temporal, and with every tensor
in bf16 the output is rounded without Triton's NaN select (see _bf16). The
arithmetic and the disabled FP fusion match the generic op. On 4096 rows it
runs 1.59x (2048 wide, 43.3 to 27.2 us), 1.40x (4096) and 1.45x (7168)
faster, and 1.22-1.29x on 512 rows. The generic op runs below 128 rows, where
the launch dominates, and when the two inputs or the two weights differ in
dtype.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.fused_eh_norm import fused_eh_norm as _generic

from ._rows import (
    load_cols,
    load_pieces,
    narrow_rows,
    pieces,
    plan,
    store_rows,
    sum_squares,
)

# Rows from which four whole rows per program pay, by warps.
FOUR_ROWS = {2: 4096, 4: 768, 8: 2048}


@triton.jit(do_not_specialize=["N"])
def _eh_kernel(E, H, EW, HW, OUT, N, META: tl.constexpr):
    D: tl.constexpr = META[0]
    EPS: tl.constexpr = META[1]
    R: tl.constexpr = META[2]
    P0: tl.constexpr = META[3]
    P1: tl.constexpr = META[4]
    P2: tl.constexpr = META[5]
    FOLD: tl.constexpr = META[6]
    FULL: tl.constexpr = META[7]
    BF16: tl.constexpr = META[8]
    TENSOR_FIRST: tl.constexpr = META[9]
    if TENSOR_FIRST:
        j = tl.program_id(0)
        block = tl.program_id(1)
    else:
        block = tl.program_id(0)
        j = tl.program_id(1)
    x = tl.where(j == 0, E, H)
    w = tl.where(j == 0, EW, HW)
    out = OUT + j * D
    rows = block * R + tl.arange(0, R)
    rmask = rows < N
    # Past the last row, a partial block rereads it and masks only its stores:
    # masked loads made some widths over 20% slower.
    if FULL:
        src = rows
    else:
        src = tl.minimum(rows, N - 1)
    x0, x1, x2 = load_pieces(x, src, rmask, P0, P1, P2, D, D, True, ".cg")
    # A whole row reads its weights along with it. A row in pieces reads them
    # together after the reduction, faster than before it or between stores.
    if P1 == 0:
        w0 = load_cols(w, 0, P0, D)
    inv = tl.rsqrt(sum_squares(x0, x1, x2, P1, P2, FOLD) / D + EPS)[:, None]
    if P1 > 0:
        w0 = load_cols(w, 0, P0, D)
        w1 = load_cols(w, P0, P1, D)
    if P2 > 0:
        w2 = load_cols(w, P0 + P1, P2, D)
    y0 = (x0 * inv) * w0
    store_rows(out, rows, rmask, y0, 0, P0, D, 2 * D, FULL, BF16, ".cs")
    if P1 > 0:
        y1 = (x1 * inv) * w1
        store_rows(out, rows, rmask, y1, P0, P1, D, 2 * D, FULL, BF16, ".cs")
    if P2 > 0:
        o = P0 + P1
        y2 = (x2 * inv) * w2
        store_rows(out, rows, rmask, y2, o, P2, D, 2 * D, FULL, BF16, ".cs")


def _config(n, d, size):
    row = d * size
    if row <= 1536:
        r, w = narrow_rows(row), 1
    elif row <= 3072 or (row <= 4096 and n < 4096):
        r, w = 1, 1
    elif row <= 4096:
        r, w = 2, 2
    elif row <= 8192 or (row <= 14336 and n >= 4096):
        r, w = 2, 4
    elif row <= 14336:
        r, w = 1, 2
    else:
        r, w = 2, 8
    r, w, single, _ = plan(d, r, w, size, 128)
    # With many rows, a program takes more of them per read of the weights:
    # four whole rows, or two rows whose pieces fold.
    _, p1, _, fold = pieces(d, w, size, single)
    if not p1:
        if n >= FOUR_ROWS.get(w, 1 << 31) and 4 * d <= 64 * w * 64:
            r = 4
        elif w == 4 and n <= 320:
            r = 1
    elif fold and w == 2 and n >= 1024 and 2 * d <= 64 * w * 128:
        r = 2
    return r, w, single


def _launch(e, h, ew, hw, out, eps, n, d, r, warps, single=False):
    size = e.element_size()
    bf16 = bool(
        e.dtype == h.dtype == ew.dtype == hw.dtype == torch.bfloat16
        and eps == eps
    )
    blocks = (n + r - 1) // r
    # The second grid axis takes at most 65536 programs.
    tensor_first = d * size > 1536 and blocks <= 65536
    p = pieces(d, warps, size, single)
    meta = (d, float(eps), r, *p, n % r == 0, bf16, tensor_first)
    return _eh_kernel[(2, blocks) if tensor_first else (blocks, 2)](
        e, h, ew, hw, out, n, meta, num_warps=warps, enable_fp_fusion=False
    )


def fused_eh_norm(
    inputs_embeds, previous_hidden, enorm_weight, hnorm_weight, eps
):
    e, h = inputs_embeds, previous_hidden
    if (
        e.dim() != 2
        or e.shape[0] < 128
        or e.shape[1] < 256
        or 2 * e.numel() >= 1 << 31
        or e.dtype != h.dtype
        or enorm_weight.dtype != hnorm_weight.dtype
    ):
        return _generic(e, h, enorm_weight, hnorm_weight, eps)
    n, d = e.shape
    out = e.new_empty(n, d + d)
    r, warps, single = _config(n, d, e.element_size())
    _launch(
        e.contiguous(),
        h.contiguous(),
        enorm_weight.contiguous(),
        hnorm_weight.contiguous(),
        out,
        eps,
        n,
        d,
        r,
        warps,
        single,
    )
    return out


__all__ = ["fused_eh_norm"]

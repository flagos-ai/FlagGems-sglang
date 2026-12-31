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

"""qwen4_hc_combine_norm for CDNA3 (gfx942)."""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.qwen4_hc_combine_norm import (
    can_use_hc_combine_norm_triton,
)
from flaggems_sglang.ops.qwen4_hc_combine_norm import (
    qwen4_hc_combine_norm as _generic,
)

from ._bf16 import (
    fast_round,
    fast_round_product,
    high_half,
    round_to_bf16,
    to_bf16,
)
from ._tiles import (
    divide,
    fold_row,
    fold_squares,
    load_row,
    scale_up,
    store_tile,
    sum_across,
    tiling,
    total,
)
from .qwen4_hc_inject_combine import injection_weight


@triton.jit
def _exact_row(
    X,
    BLOCK,
    LOGIT,
    WEIGHT,
    OUT,
    NORMED,
    D: tl.constexpr,
    HC: tl.constexpr,
    EPS: tl.constexpr,
):
    """Write a branch of a row again with the exact rounding, a small block at
    a time, which keeps the registers of this rarely taken path low."""
    B: tl.constexpr = 512
    scale = injection_weight(tl.load(LOGIT), HC)
    acc = tl.zeros((B,), tl.float32)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        x = tl.load(X + c, c < D, other=0.0).to(tl.float32)
        b = tl.load(BLOCK + c, c < D, other=0.0).to(tl.float32)
        r = round_to_bf16(x + round_to_bf16(b * scale))
        tl.store(OUT + c, high_half(r), c < D)
        acc += r * r
    inv = tl.rsqrt(tl.sum(acc) / D + EPS)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        r = tl.load(OUT + c, c < D, other=0.0).to(tl.float32)
        w = tl.load(WEIGHT + c, c < D, other=0.0).to(tl.float32)
        tl.store(NORMED + c, to_bf16(r * inv * (1.0 + w)), c < D)


@triton.jit(do_not_specialize=["S"])
def _kernel(
    X,
    BLOCK,
    LOGITS,
    WEIGHT,
    OUT,
    NORMED,
    STRIDE,
    S,
    T: tl.constexpr,
    META: tl.constexpr,
):
    """R token rows per program.

    ALL: with every branch, which reads the block output once per row and the
    norm weight once per program; what the L2 cache delivers bounds this op.
    Otherwise a program takes one branch, which has less latency.
    """
    HC: tl.constexpr = META[0]
    EPS: tl.constexpr = META[1]
    SHARED: tl.constexpr = META[2]
    ALL: tl.constexpr = META[3]
    R: tl.constexpr = META[4]
    FULL: tl.constexpr = META[5]
    D: tl.constexpr = T[0]
    TILES: tl.constexpr = T[4]
    N: tl.constexpr = HC if ALL else 1  # branches per program
    first = tl.program_id(0) * R
    branch = tl.program_id(1) + tl.arange(0, N)
    xs = ()
    blocks = ()
    for r in tl.static_range(R):
        row = first + r
        # A partial last block rereads the last row and masks only its stores.
        if not FULL:
            row = tl.minimum(row, S - 1)
        at = ((row * HC + branch) * D)[None, :, None]
        xs += (load_row(X + at, T, ".cg"),)
        blocks += (load_row(BLOCK + row * D, T, ".cg" if ALL else ""),)
    cs = ()
    parts = ()
    for r in tl.static_range(R):
        row = first + r
        live = None if FULL else row < S
        logit = tl.minimum(row, S - 1).to(tl.int64) * STRIDE + branch
        logits = tl.load(LOGITS + logit)
        w = injection_weight(logits, HC)[None, :, None]
        at = ((row * HC + branch) * D)[None, :, None]
        c = ()
        for k in tl.static_range(TILES):
            b = fast_round_product(blocks[r][k].to(tl.float32), w)
            v = fast_round(xs[r][k].to(tl.float32) + b)
            store_tile(OUT + at, high_half(v), live, k, T)
            c += (v,)
        cs += (c,)
        parts += (fold_squares(c, T),)
    if SHARED:
        weight = load_row(WEIGHT, T, "")
    else:
        weight = load_row(WEIGHT + (branch * D)[None, :, None], T, "")
    sums = sum_across(parts, R)
    L: tl.constexpr = T[1]
    check = tl.zeros((L, N, 1), tl.float32)
    for r in tl.static_range(R):
        row = first + r
        live = None if FULL else row < S
        at = ((row * HC + branch) * D)[None, :, None]
        inv = tl.rsqrt(divide(sums[r], D) + EPS)[None, :, :]
        y = ()
        for k in tl.static_range(TILES):
            v = scale_up(cs[r][k] * inv, weight[k].to(tl.float32))
            v = fast_round(v)
            store_tile(NORMED + at, high_half(v), live, k, T)
            y += (v,)
        check += fold_row(y, T)
    # A value outside fast_round's range leaves an infinity or a NaN in an
    # output, that of a combined value through its row's sum of squares. Write
    # all rows of the program again then. In the good ones among them the last
    # place of a normalized value can change, as _exact_row adds the squares in
    # another order.
    if not (tl.abs(total(check)) < float("inf")):
        # The waves of a program share a compute unit and its L1 cache, which
        # keeps their stores in order: the barrier puts these after the first.
        tl.debug_barrier()
        for i in range(tl.minimum(R, S - first) * N):
            token = first + i // N
            one = tl.program_id(1) + i % N
            j = (token * HC + one) * D
            _exact_row(
                X + j,
                BLOCK + token * D,
                LOGITS + token.to(tl.int64) * STRIDE + one,
                WEIGHT + (0 if SHARED else one * D),
                OUT + j,
                NORMED + j,
                D,
                HC,
                EPS,
            )


def _launch(args, out, normed, s, hc, d, all_, rows, warps, per_simd):
    x, block, logits, weight, eps = args[:5]
    shared = weight.numel() == d
    _kernel.run(
        x,
        block,
        logits,
        weight,
        out,
        normed,
        logits.stride(0),
        s,
        tiling(d, warps),
        (hc, float(eps), shared, bool(all_), rows, s % rows == 0),
        grid=((s + rows - 1) // rows, 1 if all_ else hc),
        warmup=False,
        num_warps=warps,
        waves_per_eu=per_simd,
        enable_fp_fusion=False,
    )


def _config(s, hc, d):
    """(every branch in a program, rows per program, waves per program, waves
    per SIMD or 0 for any). A simple rule close to the fastest choices in
    sweeps on an MI308X."""
    size = hc * d
    if d % 8:
        return 0, 1, 1 if d <= 8192 else 4, 0
    if s * size < 5 << 20:
        if s * hc >= (256 if d < 4096 else 512) and d <= 8192:
            return 0, 1, 1, 0
        return 0, 1, 4 if d >= 2048 else 2, 0
    if hc not in (1, 2, 4) or s * hc < 2048:
        few = s * hc < 2048 and d >= 4096 or d > 8192
        return 0, 1, 4 if few else 1, 0
    if 8192 < size <= 10240 and s >= 1536:
        return 1, 2, 4, 3
    if size <= 6144:
        return 1, 1, 1, 0 if size <= 2048 else 3
    if size <= 12288:
        return 1, 1, 2, 3
    return 1, 1, 4 if size <= 32768 else 8, 3 if size <= 24576 else 0


def qwen4_hc_combine_norm(
    residual, block_output, injection_logits, norm_weight, eps, hc_count
):
    args = (residual, block_output, injection_logits, norm_weight)
    if (
        not isinstance(hc_count, int)
        or not 1 <= hc_count <= 8
        or not all(t.dtype == torch.bfloat16 for t in args)
        or residual.ndim != 2
        or block_output.ndim != 2
        or injection_logits.ndim != 2
        or norm_weight.ndim > 2
        or residual.shape[1] % hc_count
        or not 0 < residual.numel() < 1 << 31
        or not eps > 0
    ):
        return _generic(*args, eps, hc_count)
    s, d = residual.shape[0], residual.shape[1] // hc_count
    if (
        not 32 <= d <= 16384
        # Accesses to rows of other widths are split, which needs more data to
        # pay. Rows of odd width also take a register for each element.
        or d % 8
        and (residual.numel() < 1 << 19 or d % 2)
        or block_output.shape != (s, d)
        or injection_logits.shape != (s, hc_count)
        or norm_weight.numel() not in (d, hc_count * d)
        or not can_use_hc_combine_norm_triton(
            injection_logits, block_output, residual, norm_weight
        )
    ):
        return _generic(*args, eps, hc_count)
    out, normed = torch.empty_like(residual), torch.empty_like(residual)
    config = _config(s, hc_count, d)
    _launch((*args, eps), out, normed, s, hc_count, d, *config)
    return out, normed


__all__ = ["qwen4_hc_combine_norm"]

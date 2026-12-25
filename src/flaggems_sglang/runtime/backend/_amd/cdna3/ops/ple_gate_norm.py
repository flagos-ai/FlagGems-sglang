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

"""ple_gate_norm for CDNA3 (gfx942)."""

import math

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.ple_gate_norm import can_use_ple_gate_norm_triton
from flaggems_sglang.ops.ple_gate_norm import ple_gate_norm as _generic

from ._bf16 import (
    fast_round,
    fast_round_product,
    high_half,
    round_to_bf16,
    to_bf16,
)
from ._tiles import (
    divide,
    load_row,
    scale_up,
    store_tile,
    sum_row,
    sum_squares,
    tiling,
    to_fp32,
)


@triton.jit
def _gate(total, RSQRT_D: tl.constexpr):
    """The gate of a dot product, rounded wherever the reference stores it."""
    t = total.to(tl.bfloat16).to(tl.float32)
    t = (t * RSQRT_D).to(tl.bfloat16).to(tl.float32)
    sign = tl.where(t > 0.0, 1.0, tl.where(t < 0.0, -1.0, 0.0))
    root = sign * tl.sqrt(tl.maximum(tl.abs(t), 1.0e-6))
    root = root.to(tl.bfloat16).to(tl.float32)
    return tl.sigmoid(root).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _exact_row(
    KEY,
    QUERY,
    VALUE,
    KW,
    QW,
    CW,
    GATED,
    NORMED,
    D: tl.constexpr,
    EPS: tl.constexpr,
    RSQRT_D: tl.constexpr,
):
    """Write a row again with the exact rounding, a small block at a time.

    Run-time loops keep the registers of this rarely taken path below those of
    the main one, whose waves per SIMD they would otherwise limit.
    """
    B: tl.constexpr = 512
    tl.debug_barrier()  # the first stores of the row land before these
    k2 = tl.zeros((B,), tl.float32)
    q2 = tl.zeros((B,), tl.float32)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        k = tl.load(KEY + c, c < D, other=0.0).to(tl.float32)
        q = tl.load(QUERY + c, c < D, other=0.0).to(tl.float32)
        k2 += k * k
        q2 += q * q
    ki = tl.rsqrt(tl.sum(k2) / D + EPS)
    qi = tl.rsqrt(tl.sum(q2) / D + EPS)
    acc = tl.zeros((B,), tl.float32)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        k = tl.load(KEY + c, c < D, other=0.0).to(tl.float32)
        q = tl.load(QUERY + c, c < D, other=0.0).to(tl.float32)
        kw = tl.load(KW + c, c < D, other=0.0).to(tl.float32)
        qw = tl.load(QW + c, c < D, other=0.0).to(tl.float32)
        k = round_to_bf16(k * ki * (1.0 + kw))
        q = round_to_bf16(q * qi * (1.0 + qw))
        acc += round_to_bf16(k * q)
    gate = _gate(tl.sum(acc), RSQRT_D)
    acc = tl.zeros((B,), tl.float32)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        v = tl.load(VALUE + c, c < D, other=0.0).to(tl.float32)
        g = round_to_bf16(gate * v)
        tl.store(GATED + c, high_half(g), c < D)
        acc += g * g
    inv = tl.rsqrt(tl.sum(acc) / D + EPS)
    for at in tl.range(0, D, B):
        c = at + tl.arange(0, B)
        g = tl.load(GATED + c, c < D, other=0.0).to(tl.float32)
        cw = tl.load(CW + c, c < D, other=0.0).to(tl.float32)
        tl.store(NORMED + c, to_bf16(g * inv * (1.0 + cw)), c < D)


@triton.jit
def _kernel(
    KEY,
    QUERY,
    VALUE,
    KW,
    QW,
    CW,
    GATED,
    NORMED,
    T: tl.constexpr,
    META: tl.constexpr,
):
    EPS: tl.constexpr = META[0]
    RSQRT_D: tl.constexpr = META[1]
    HC: tl.constexpr = META[2]
    D: tl.constexpr = T[0]
    TILES: tl.constexpr = T[4]
    token = tl.program_id(0)
    w = tl.program_id(1) * D
    at = token * (HC * D) + w
    kraw = load_row(KEY + at, T, ".cg")
    qraw = load_row(QUERY + at, T, ".cg")
    kw = load_row(KW + w, T, "")
    qw = load_row(QW + w, T, "")
    key = to_fp32(kraw, T)
    ki = tl.rsqrt(divide(sum_squares(key, T), D) + EPS)[None, :, None]
    query = to_fp32(qraw, T)
    qi = tl.rsqrt(divide(sum_squares(query, T), D) + EPS)[None, :, None]
    products = ()
    for k in tl.static_range(TILES):
        x = fast_round(scale_up(key[k] * ki, kw[k].to(tl.float32)))
        y = fast_round(scale_up(query[k] * qi, qw[k].to(tl.float32)))
        products += (fast_round(x * y),)
    value = load_row(VALUE + token * D, T, "")
    total = sum_row(products, T)
    gate = _gate(total, RSQRT_D)[None, :, None]
    cw = load_row(CW + w, T, "")
    gated = ()
    for k in tl.static_range(TILES):
        g = fast_round_product(value[k].to(tl.float32), gate)
        store_tile(GATED + at, high_half(g), None, k, T)
        gated += (g,)
    inv = tl.rsqrt(divide(sum_squares(gated, T), D) + EPS)[None, :, None]
    normed = ()
    for k in tl.static_range(TILES):
        n = fast_round(scale_up(gated[k] * inv, cw[k].to(tl.float32)))
        store_tile(NORMED + at, high_half(n), None, k, T)
        normed += (n,)
    # A value outside fast_round's range leaves an infinity or a NaN in the dot
    # product or in an output, that of a gated value through the row's sum of
    # squares. Write such a row again.
    check = tl.abs(total) + tl.abs(sum_row(normed, T))
    if not (tl.sum(check) < float("inf")):
        _exact_row(
            KEY + at,
            QUERY + at,
            VALUE + token * D,
            KW + w,
            QW + w,
            CW + w,
            GATED + at,
            NORMED + at,
            D,
            EPS,
            RSQRT_D,
        )


def _launch(args, gated, normed, eps, t, hc, d, warps, waves):
    _kernel.run(
        *args,
        gated,
        normed,
        tiling(d, warps),
        (float(eps), 1.0 / math.sqrt(d), hc),
        grid=(t, hc),
        warmup=False,
        num_warps=warps,
        waves_per_eu=waves,
        enable_fp_fusion=False,
    )


def _config(t, hc, d):
    """(waves per program, waves per SIMD or 0 for any).

    A simple rule close to the fastest choices in sweeps on an MI308X.
    """
    few = t * hc < 256
    if d > (3072 if few else 5120):
        return 4, 0
    if d > 3072:
        return 1, 2
    return 1, 3 if few or d > 2560 else 0


def ple_gate_norm(
    key, query, value, key_weight, query_weight, conv_weight, hc_count, eps
):
    args = (key, query, value, key_weight, query_weight, conv_weight)
    if not (
        can_use_ple_gate_norm_triton(*args, hc_count)
        and all(t.dtype == torch.bfloat16 for t in args)
        and hc_count <= 65536  # the limit of the grid's second axis
        and 32 <= key.shape[-1] <= 16384
        and key.shape[-1] % 8 == 0
        and 0 < key.numel() < 1 << 31
        and eps > 0
    ):
        return _generic(*args, hc_count, eps)
    gated, normed = torch.empty_like(key), torch.empty_like(key)
    _launch(args, gated, normed, eps, *key.shape, *_config(*key.shape))
    return gated, normed


__all__ = ["ple_gate_norm"]

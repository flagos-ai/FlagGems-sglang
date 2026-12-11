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

"""fused_norm_rope_stacked for CDNA3 (gfx942).

The generic kernel gives each program one token of one layer with 8 warps,
2 elements per thread for 8 heads of 128 on 64-lane waves, and pairs each
rotary element with its partner through tl.gather. Here a program covers
4 KB of K per wave (2 tokens of 8 x 128 bf16 heads), the rotary half pairs
come from loading the two halves of the rotary dims separately, as in the
reference, and loads and stores are non-temporal. The arithmetic order and
the disabled FP fusion match the generic kernel. With 8 layers of 8 x 128
bf16 heads it runs 1.2-2.4x faster from 128 tokens (431.1 to 178.0 us at
8192); 1-4 heads per token gain 4.6-5.9x (4 layers, 4096 tokens). Below a
program count that leaves the CUs underfilled (400 when each token's K is
wider than 1 KB, otherwise 128), where the generic kernel's 8 warps per row
finish sooner, for zero KV heads, and for a rotary_dim outside
``[0, head_dim]`` or an odd one, the generic op runs.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.fused_norm_rope_stacked import (
    fused_norm_rope_stacked as _generic,
)

_WAVE_BYTES = 4096
_MAX_TOKENS = 16


@triton.jit(do_not_specialize=["T", "SC"])
def _norm_rope_stacked_kernel(
    KV,
    W,
    E,
    C,
    P,
    KO,
    VO,
    T,
    SC,
    L: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    BHALF: tl.constexpr,
    BREST: tl.constexpr,
    BV: tl.constexpr,
):
    HALF: tl.constexpr = RD // 2
    REST: tl.constexpr = D - RD
    # Consecutive programs take the layers of the same tokens, which sit
    # next to each other in kv.
    layer = tl.program_id(0) % L
    tok = tl.program_id(0) // L * BT + tl.arange(0, BT)
    head = tl.arange(0, BH)
    tmask = tok < T
    m2 = tmask[:, None] & (head < H)[None, :]
    row = (tok[:, None] * L + layer) * (2 * H * D) + head[None, :] * D
    orow = ((layer * T + tok[:, None]) * H + head[None, :]) * D

    ss = tl.zeros((BT, BH), tl.float32)
    if HALF > 0:
        j = tl.arange(0, BHALF)
        jm = j < HALF
        m3 = m2[:, :, None] & jm[None, None, :]
        ka = tl.load(
            KV + row[:, :, None] + j[None, None, :],
            m3,
            0.0,
            cache_modifier=".cg",
        )
        kb = tl.load(
            KV + row[:, :, None] + HALF + j[None, None, :],
            m3,
            0.0,
            cache_modifier=".cg",
        )
        ka = ka.to(tl.float32)
        kb = kb.to(tl.float32)
        ss += tl.sum(ka * ka, 2) + tl.sum(kb * kb, 2)
    if REST > 0:
        r = tl.arange(0, BREST)
        rm = r < REST
        mr = m2[:, :, None] & rm[None, None, :]
        kr = tl.load(
            KV + row[:, :, None] + RD + r[None, None, :],
            mr,
            0.0,
            cache_modifier=".cg",
        )
        kr = kr.to(tl.float32)
        ss += tl.sum(kr * kr, 2)
    eps = tl.load(E + layer).to(tl.float32)
    inv = tl.rsqrt(ss / D + eps)[:, :, None]

    if HALF > 0:
        wa = tl.load(W + layer * D + j, jm, 0.0).to(tl.float32)
        wb = tl.load(W + layer * D + HALF + j, jm, 0.0).to(tl.float32)
        na = ka * inv * wa[None, None, :]
        nb = kb * inv * wb[None, None, :]
        pos = tl.load(P + tok, tmask, 0)
        cm = tmask[:, None] & jm[None, :]
        cs = C + pos[:, None] * SC + j[None, :]
        cos = tl.load(cs, cm, 0.0).to(tl.float32)[:, None, :]
        sin = tl.load(cs + HALF, cm, 0.0).to(tl.float32)[:, None, :]
        oa = na * cos - nb * sin
        ob = nb * cos + na * sin
        out = KO + orow[:, :, None] + j[None, None, :]
        tl.store(out, oa.to(KO.dtype.element_ty), m3, cache_modifier=".cs")
        tl.store(
            out + HALF, ob.to(KO.dtype.element_ty), m3, cache_modifier=".cs"
        )
    if REST > 0:
        wr = tl.load(W + layer * D + RD + r, rm, 0.0).to(tl.float32)
        nr = kr * inv * wr[None, None, :]
        out = KO + orow[:, :, None] + RD + r[None, None, :]
        tl.store(out, nr.to(KO.dtype.element_ty), mr, cache_modifier=".cs")

    v = tl.arange(0, BV)
    vm = tmask[:, None] & (v < H * D)[None, :]
    src = (tok[:, None] * L + layer) * (2 * H * D) + H * D + v[None, :]
    dst = (layer * T + tok[:, None]) * (H * D) + v[None, :]
    vv = tl.load(KV + src, vm, cache_modifier=".cg")
    tl.store(VO + dst, vv, vm, cache_modifier=".cs")


def fused_norm_rope_stacked(
    kv,
    k_norm_weight,
    eps,
    cos_sin_cache,
    positions,
    num_kv_heads,
    head_dim,
    rotary_dim,
):
    t, layers, _ = kv.shape
    bh = 1 << (max(num_kv_heads, 1) - 1).bit_length()
    bd = 1 << (head_dim - 1).bit_length()
    token_bytes = bh * bd * kv.element_size()
    bt = max(1, min(_MAX_TOKENS, _WAVE_BYTES // token_bytes))
    n_programs = (t + bt - 1) // bt * layers
    # Wide K per token underfills the CUs longer; narrow K is already
    # faster than the generic 8-warp launch from ~128 programs up.
    min_programs = (
        400 if num_kv_heads * head_dim * kv.element_size() > 1024 else 128
    )
    if (
        num_kv_heads == 0
        or not 0 <= rotary_dim <= head_dim
        or rotary_dim % 2
        or n_programs < min_programs
    ):
        return _generic(
            kv,
            k_norm_weight,
            eps,
            cos_sin_cache,
            positions,
            num_kv_heads,
            head_dim,
            rotary_dim,
        )
    h, d, rd = (num_kv_heads, head_dim, rotary_dim)
    k = torch.empty((layers, t, h, d), dtype=kv.dtype, device=kv.device)
    v = torch.empty_like(k)
    kv = kv.contiguous()
    w = k_norm_weight.reshape(layers, d).contiguous()
    e = eps.reshape(layers).contiguous()
    c = cos_sin_cache.contiguous()
    pos = positions.reshape(-1).contiguous()

    warps = max(1, min(8, token_bytes // _WAVE_BYTES))
    _norm_rope_stacked_kernel[(n_programs,)](
        kv,
        w,
        e,
        c,
        pos,
        k,
        v,
        t,
        c.stride(0),
        L=layers,
        H=h,
        D=d,
        RD=rd,
        BT=bt,
        BH=bh,
        BHALF=1 << (max(1, rd // 2) - 1).bit_length(),
        BREST=1 << (max(1, d - rd) - 1).bit_length(),
        BV=1 << (h * d - 1).bit_length(),
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return (k, v)


__all__ = ["fused_norm_rope_stacked"]

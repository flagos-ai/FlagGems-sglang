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

"""fused_qk_gemma_rmsnorm_rope_gate for CDNA3 (gfx942).

The generic op takes its row-pair kernel with 8 head rows and 4 warps from
64K head rows up and a per-head kernel below, both with 4 elements per
thread on 64-lane waves and the token count as a compile-time constant.
Here the row-pair kernel runs at every size with 2-8 KB of query heads per
program by size (8-32 heads of 128 in bf16) on two waves, one without the
gate from 64K query head rows up, loads and stores are non-temporal, both
bf16 roundings skip Triton's NaN select when every floating-point input is
bf16 and ``eps`` is not a NaN (see _bf16), and the token and Q-block counts
are run-time arguments that do not specialize the kernel cache. Exact tiles
(full programs and power-of-two rotary / head dims) compile the masks out.
The arithmetic and the disabled FP fusion match the generic row-pair
kernel. With 32 query and 8 KV heads of 128 in bf16 and the gate it runs
1.4x faster at 512 tokens, 1.7x at 4096 (105.0 to 62.9 us) and 1.8x at
16384.
"""

import torch
import triton
import triton.language as tl

from ._bf16 import round_to_bf16, to_bf16


@triton.jit
def _pair_rows(
    X,
    W,
    C,
    P,
    Y,
    G,
    block,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    EPS: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    WS: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    PS: tl.constexpr,
    GATE: tl.constexpr,
    R: tl.constexpr,
    BP: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BF16: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = block * R + tl.arange(0, R)
    token = row // H
    valid = token < T
    base = token * XS0 + row % H * D * (1 + GATE) * XS1
    out = row * D
    half: tl.constexpr = RD // 2
    pair = tl.arange(0, BP)
    pmask = valid[:, None] & (pair < half)[None, :]
    if EXACT:
        x1 = tl.load(
            X + base[:, None] + pair[None, :] * XS1, cache_modifier=".cg"
        ).to(tl.float32)
        x2 = tl.load(
            X + base[:, None] + (half + pair[None, :]) * XS1,
            cache_modifier=".cg",
        ).to(tl.float32)
    else:
        x1 = tl.load(
            X + base[:, None] + pair[None, :] * XS1,
            pmask,
            0,
            cache_modifier=".cg",
        ).to(tl.float32)
        x2 = tl.load(
            X + base[:, None] + (half + pair[None, :]) * XS1,
            pmask,
            0,
            cache_modifier=".cg",
        ).to(tl.float32)
    squares = tl.sum(x1 * x1 + x2 * x2, 1)
    if RD < D:
        tail = tl.arange(0, BT)
        tmask = valid[:, None] & (tail < D - RD)[None, :]
        if EXACT:
            xt = tl.load(
                X + base[:, None] + (RD + tail[None, :]) * XS1,
                cache_modifier=".cg",
            ).to(tl.float32)
        else:
            xt = tl.load(
                X + base[:, None] + (RD + tail[None, :]) * XS1,
                tmask,
                0,
                cache_modifier=".cg",
            ).to(tl.float32)
        squares += tl.sum(xt * xt, 1)
    inv = tl.rsqrt(squares / D + EPS)[:, None]
    if RD > 0:
        if EXACT:
            w1 = tl.load(W + pair * WS).to(tl.float32)
            w2 = tl.load(W + (half + pair) * WS).to(tl.float32)
        else:
            w1 = tl.load(W + pair * WS, pair < half, 0).to(tl.float32)
            w2 = tl.load(W + (half + pair) * WS, pair < half, 0).to(tl.float32)
        n1 = x1 * inv * (w1[None, :] + 1.0)
        n2 = x2 * inv * (w2[None, :] + 1.0)
        if BF16:
            n1 = round_to_bf16(n1)
            n2 = round_to_bf16(n2)
        else:
            n1 = n1.to(Y.dtype.element_ty).to(tl.float32)
            n2 = n2.to(Y.dtype.element_ty).to(tl.float32)
        if EXACT:
            pos = tl.load(P + token * PS)
            cs = C + pos[:, None] * CS0
            cos = tl.load(cs + pair[None, :] * CS1).to(tl.float32)
            sin = tl.load(cs + (half + pair[None, :]) * CS1).to(tl.float32)
        else:
            pos = tl.load(P + token * PS, valid, 0)
            cs = C + pos[:, None] * CS0
            cos = tl.load(cs + pair[None, :] * CS1, pmask, 0).to(tl.float32)
            sin = tl.load(cs + (half + pair[None, :]) * CS1, pmask, 0).to(
                tl.float32
            )
        o1 = n1 * cos - n2 * sin
        o2 = n2 * cos + n1 * sin
        if BF16:
            o1 = to_bf16(o1)
            o2 = to_bf16(o2)
        if EXACT:
            tl.store(
                Y + out[:, None] + pair[None, :], o1, cache_modifier=".cs"
            )
            tl.store(
                Y + out[:, None] + half + pair[None, :],
                o2,
                cache_modifier=".cs",
            )
        else:
            tl.store(
                Y + out[:, None] + pair[None, :],
                o1,
                pmask,
                cache_modifier=".cs",
            )
            tl.store(
                Y + out[:, None] + half + pair[None, :],
                o2,
                pmask,
                cache_modifier=".cs",
            )
    if RD < D:
        if EXACT:
            wt = tl.load(W + (RD + tail) * WS).to(tl.float32)
            nt = xt * inv * (wt[None, :] + 1.0)
            if BF16:
                nt = to_bf16(nt)
            tl.store(
                Y + out[:, None] + RD + tail[None, :],
                nt,
                cache_modifier=".cs",
            )
        else:
            wt = tl.load(W + (RD + tail) * WS, tail < D - RD, 0).to(tl.float32)
            nt = xt * inv * (wt[None, :] + 1.0)
            if BF16:
                nt = to_bf16(nt)
            tl.store(
                Y + out[:, None] + RD + tail[None, :],
                nt,
                tmask,
                cache_modifier=".cs",
            )
    if GATE:
        d = tl.arange(0, BD)
        gmask = valid[:, None] & (d < D)[None, :]
        if EXACT:
            gate = tl.load(
                X + base[:, None] + (D + d[None, :]) * XS1,
                cache_modifier=".cg",
            )
            tl.store(G + out[:, None] + d[None, :], gate, cache_modifier=".cs")
        else:
            gate = tl.load(
                X + base[:, None] + (D + d[None, :]) * XS1,
                gmask,
                0,
                cache_modifier=".cg",
            )
            tl.store(
                G + out[:, None] + d[None, :],
                gate,
                gmask,
                cache_modifier=".cs",
            )


@triton.jit(do_not_specialize=["T", "q_blocks"])
def _qk_norm_rope_gate_kernel(
    Q, K, QW, KW, C, P, QO, KO, GO, T, q_blocks, META: tl.constexpr
):
    # Token and Q-block counts are run-time values; do_not_specialize keeps
    # Triton from also keying the cache on "equals 1" / "divisible by 16".
    NQ: tl.constexpr = META[0]
    NK: tl.constexpr = META[1]
    D: tl.constexpr = META[2]
    RD: tl.constexpr = META[3]
    EPS: tl.constexpr = META[4]
    QS0: tl.constexpr = META[5]
    QS1: tl.constexpr = META[6]
    KS0: tl.constexpr = META[7]
    KS1: tl.constexpr = META[8]
    QWS: tl.constexpr = META[9]
    KWS: tl.constexpr = META[10]
    CS0: tl.constexpr = META[11]
    CS1: tl.constexpr = META[12]
    PS: tl.constexpr = META[13]
    GATE: tl.constexpr = META[14]
    R: tl.constexpr = META[15]
    BP: tl.constexpr = META[16]
    BT: tl.constexpr = META[17]
    BD: tl.constexpr = META[18]
    BF16: tl.constexpr = META[19]
    EXACT: tl.constexpr = META[20]
    block = tl.program_id(0)
    if block < q_blocks:
        _pair_rows(
            Q,
            QW,
            C,
            P,
            QO,
            GO,
            block,
            T,
            NQ,
            D,
            RD,
            EPS,
            QS0,
            QS1,
            QWS,
            CS0,
            CS1,
            PS,
            GATE,
            R,
            BP,
            BT,
            BD,
            BF16,
            EXACT,
        )
    else:
        _pair_rows(
            K,
            KW,
            C,
            P,
            KO,
            GO,
            block - q_blocks,
            T,
            NK,
            D,
            RD,
            EPS,
            KS0,
            KS1,
            KWS,
            CS0,
            CS1,
            PS,
            False,
            R,
            BP,
            BT,
            BD,
            BF16,
            EXACT,
        )


def _launch(
    q_gate,
    k,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    eps,
    num_q_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    has_gate,
    rows,
    warps,
):
    t = q_gate.shape[0]
    dtype, device = q_gate.dtype, q_gate.device
    q_out = torch.empty(
        (t, num_q_heads * head_dim), dtype=dtype, device=device
    )
    k_out = torch.empty(
        (t, num_kv_heads * head_dim), dtype=dtype, device=device
    )
    gate_out = (
        torch.empty((t, num_q_heads, head_dim), dtype=dtype, device=device)
        if has_gate
        else None
    )
    q_blocks = (t * num_q_heads + rows - 1) // rows
    k_blocks = (t * num_kv_heads + rows - 1) // rows
    if q_blocks + k_blocks == 0:
        return (q_out, k_out, gate_out)
    qs = q_gate.stride()
    ks = k.stride()
    cs = cos_sin_cache.stride()
    bp = 1 << (max(1, rotary_dim // 2) - 1).bit_length()
    bt = 1 << (max(1, head_dim - rotary_dim) - 1).bit_length()
    bd = 1 << (head_dim - 1).bit_length()
    exact = (
        t * num_q_heads % rows == 0
        and t * num_kv_heads % rows == 0
        and bd == head_dim
        and (rotary_dim == 0 or bp == rotary_dim // 2)
        and (rotary_dim == head_dim or bt == head_dim - rotary_dim)
    )
    _qk_norm_rope_gate_kernel.run(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        q_out,
        k_out,
        gate_out if has_gate else q_out,
        t,
        q_blocks,
        (
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            eps,
            qs[0],
            qs[1],
            ks[0],
            ks[1],
            q_weight.stride(0),
            k_weight.stride(0),
            cs[0],
            cs[1],
            positions.stride(0),
            has_gate,
            rows,
            bp,
            bt,
            bd,
            bool(
                eps == eps
                and q_gate.dtype
                == k.dtype
                == q_weight.dtype
                == k_weight.dtype
                == cos_sin_cache.dtype
                == torch.bfloat16
            ),
            exact,
        ),
        grid=(q_blocks + k_blocks,),
        warmup=False,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return (q_out, k_out, gate_out)


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate,
    k,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    eps,
    num_q_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    has_gate,
):
    total = q_gate.shape[0] * num_q_heads
    program_bytes = 2048 if total < 8192 else 4096 if total < 32768 else 8192
    head_bytes = (1 << (head_dim - 1).bit_length()) * q_gate.element_size()
    return _launch(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        eps,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        has_gate,
        max(1, program_bytes // head_bytes),
        1 if not has_gate and total >= 65536 else 2,
    )


__all__ = ["fused_qk_gemma_rmsnorm_rope_gate"]

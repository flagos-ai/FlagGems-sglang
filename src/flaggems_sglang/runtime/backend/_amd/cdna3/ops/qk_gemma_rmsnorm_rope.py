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

"""qk_gemma_rmsnorm_rope for CDNA3 (gfx942).

The generic kernel tiles 4-32 heads per program with 4 warps, 4 elements per
thread for 8 heads of 128 on 64-lane waves, and takes the token count as a
compile-time constant, so every new token count compiles a new kernel. On
gfx942 the remaining gap to the memory floor is about half from the two
software fp32-to-bf16 roundings (the one that mirrors the unfused
GemmaRMSNorm output and the final one) and about half from the per-thread
cos, sin and weight loads. Here two waves take 2-8 KB of heads per program
by size (8-32 heads of 128 in bf16), loads and stores are non-temporal,
both roundings skip Triton's NaN select when every floating-point input is
bf16 and ``eps`` is not a NaN (see _bf16), and the token and Q-block counts
are run-time arguments that do not specialize the kernel cache. The
arithmetic and the disabled FP fusion match the generic kernel. With 32
query and 8 KV heads of 128 in bf16 it runs 1.2x faster at 512 tokens, 1.7x
at 4096 (75.3 to 44.1 us) and 1.9x at 16384. The interleaved (GPT-J)
rotation, whose stride-2 loads favour the generic launch, keeps the generic
op.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.qk_gemma_rmsnorm_rope import (
    qk_gemma_rmsnorm_rope as _generic,
)

from ._bf16 import round_to_bf16, to_bf16


@triton.jit
def _norm_rope(
    X,
    W,
    C,
    P,
    Y,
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
    R: tl.constexpr,
    BP: tl.constexpr,
    BT: tl.constexpr,
    TOKEN: tl.constexpr,
    BF16: tl.constexpr,
):
    half: tl.constexpr = RD // 2
    pair = tl.arange(0, BP)
    if TOKEN:
        # R divides H: the R heads of a program belong to one token.
        token = block // (H // R)
        head = block % (H // R) * R + tl.arange(0, R)
        valid = head < H
        base = token * XS0 + head * D * XS1
        out = (token * H + head) * D
        pos = tl.load(P + token * PS)
        cos = tl.load(C + pos * CS0 + pair * CS1, pair < half, 0)[None, :]
        sin = tl.load(C + pos * CS0 + (half + pair) * CS1, pair < half, 0)[
            None, :
        ]
    else:
        row = block * R + tl.arange(0, R)
        token = row // H
        valid = token < T
        base = token * XS0 + row % H * D * XS1
        out = row * D
        pmask = valid[:, None] & (pair < half)[None, :]
        pos = tl.load(P + token * PS, valid, 0)
        cs = C + pos[:, None] * CS0
        cos = tl.load(cs + pair[None, :] * CS1, pmask, 0)
        sin = tl.load(cs + (half + pair[None, :]) * CS1, pmask, 0)
    pmask = valid[:, None] & (pair < half)[None, :]
    x1 = tl.load(
        X + base[:, None] + pair[None, :] * XS1, pmask, 0, cache_modifier=".cg"
    ).to(tl.float32)
    x2 = tl.load(
        X + base[:, None] + (half + pair[None, :]) * XS1,
        pmask,
        0,
        cache_modifier=".cg",
    ).to(tl.float32)
    squares = tl.sum(x1 * x1 + x2 * x2, 1)
    if RD < D:
        tail = RD + tl.arange(0, BT)
        tmask = valid[:, None] & (tail < D)[None, :]
        xt = tl.load(
            X + base[:, None] + tail[None, :] * XS1,
            tmask,
            0,
            cache_modifier=".cg",
        ).to(tl.float32)
        squares += tl.sum(xt * xt, 1)
    inv = tl.rsqrt(squares / D + EPS)[:, None]
    if RD > 0:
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
        cos = cos.to(tl.float32)
        sin = sin.to(tl.float32)
        o1 = n1 * cos - n2 * sin
        o2 = n2 * cos + n1 * sin
        if BF16:
            o1 = to_bf16(o1)
            o2 = to_bf16(o2)
        tl.store(
            Y + out[:, None] + pair[None, :], o1, pmask, cache_modifier=".cs"
        )
        tl.store(
            Y + out[:, None] + half + pair[None, :],
            o2,
            pmask,
            cache_modifier=".cs",
        )
    if RD < D:
        wt = tl.load(W + tail * WS, tail < D, 0).to(tl.float32)
        nt = xt * inv * (wt[None, :] + 1.0)
        if BF16:
            nt = to_bf16(nt)
        tl.store(
            Y + out[:, None] + tail[None, :], nt, tmask, cache_modifier=".cs"
        )


@triton.jit(do_not_specialize=["T", "q_blocks"])
def _qk_norm_rope_kernel(
    Q, K, QW, KW, C, P, QO, KO, T, q_blocks, META: tl.constexpr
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
    RQ: tl.constexpr = META[14]
    RK: tl.constexpr = META[15]
    BP: tl.constexpr = META[16]
    BT: tl.constexpr = META[17]
    Q_TOKEN: tl.constexpr = META[18]
    K_TOKEN: tl.constexpr = META[19]
    BF16: tl.constexpr = META[20]
    block = tl.program_id(0)
    if block < q_blocks:
        _norm_rope(
            Q,
            QW,
            C,
            P,
            QO,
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
            RQ,
            BP,
            BT,
            Q_TOKEN,
            BF16,
        )
    else:
        _norm_rope(
            K,
            KW,
            C,
            P,
            KO,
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
            RK,
            BP,
            BT,
            K_TOKEN,
            BF16,
        )


def qk_gemma_rmsnorm_rope(
    q,
    k,
    q_weight,
    k_weight,
    positions,
    cos_sin_cache,
    eps,
    head_dim,
    rotary_dim,
    is_neox_style,
):
    if not is_neox_style:
        return _generic(
            q,
            k,
            q_weight,
            k_weight,
            positions,
            cos_sin_cache,
            eps,
            head_dim,
            rotary_dim,
            is_neox_style,
        )
    t, qcols = q.shape
    nq = qcols // head_dim
    nk = k.shape[1] // head_dim
    total = t * nq
    program_bytes = 2048 if total < 8192 else 4096 if total < 32768 else 8192
    head_bytes = (1 << (head_dim - 1).bit_length()) * q.element_size()
    rows = max(1, program_bytes // head_bytes)
    rq = min(rows, 1 << (nq - 1).bit_length())
    rk = min(rows, 1 << (nk - 1).bit_length())
    q_token = nq % rq == 0
    k_token = nk % rk == 0
    q_blocks = t * (nq // rq) if q_token else (t * nq + rq - 1) // rq
    k_blocks = t * (nk // rk) if k_token else (t * nk + rk - 1) // rk
    qo = torch.empty_like(q, memory_format=torch.contiguous_format)
    ko = torch.empty_like(k, memory_format=torch.contiguous_format)
    if q_blocks + k_blocks == 0:
        return (qo, ko)
    qs = q.stride()
    ks = k.stride()
    cs = cos_sin_cache.stride()
    _qk_norm_rope_kernel.run(
        q,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        qo,
        ko,
        t,
        q_blocks,
        (
            nq,
            nk,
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
            rq,
            rk,
            1 << (max(1, rotary_dim // 2) - 1).bit_length(),
            1 << (max(1, head_dim - rotary_dim) - 1).bit_length(),
            q_token,
            k_token,
            bool(
                eps == eps
                and q.dtype
                == k.dtype
                == q_weight.dtype
                == k_weight.dtype
                == cos_sin_cache.dtype
                == torch.bfloat16
            ),
        ),
        grid=(q_blocks + k_blocks,),
        warmup=False,
        num_warps=2,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return (qo, ko)


__all__ = ["qk_gemma_rmsnorm_rope"]

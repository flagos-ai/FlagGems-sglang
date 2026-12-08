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

"""gemma_qkv_rmsnorm for CDNA3 (gfx942).

The generic op normalizes Q, K and V in place with 4 warps per tile of 4-16
head rows, picks the tensor of each program at run time and loads the weight
row once per head row. Here one wave normalizes 2 KB of head rows per program
(8 rows of a 128-wide bf16 head), the Q, K and V programs take separate code
paths in one launch, each program loads its weight row once, the token
count is a run-time argument instead of a compile-time one, and bf16 is
rounded without Triton's NaN select when the weights are bf16 too (see
_bf16). The arithmetic and the disabled FP fusion match the generic op.
Loads and stores carry non-temporal hints: streaming in place, a gfx942
pass takes about twice as long as into a fresh buffer, and the hints recover
most of that. With 32 query and 8 KV heads of 128 in bf16 it runs
1.4-1.8x faster from 512 tokens (82.3 to 46.9 us at 4096) and 2.7x at
16384. Heads that are not contiguous along head_dim, or rows wider than
2 KB, keep the generic op.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.gemma_qkv_rmsnorm import gemma_qkv_rmsnorm as _generic

from ._bf16 import to_bf16

_WAVE_BYTES = 2048


@triton.jit
def _norm_rows(
    X,
    W,
    block,
    n_rows,
    stride,
    w_stride,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    BF16: tl.constexpr,
):
    row = block * R + tl.arange(0, R)
    col = tl.arange(0, BD)
    offset = (row // H)[:, None] * stride + (row % H)[:, None] * D + col
    mask = (row < n_rows)[:, None] & (col < D)[None, :]
    x = tl.load(X + offset, mask, other=0, cache_modifier=".cg")
    x = x.to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 1)[:, None] / D + eps)
    if SCALE:
        w = tl.load(W + col * w_stride, col < D, other=0).to(tl.float32)
        y = y * w[None, :]
    if BF16:
        y = to_bf16(y)
    tl.store(X + offset, y, mask, cache_modifier=".cs")


@triton.jit(do_not_specialize=["n_q", "n_kv"])
def _qkv_rmsnorm_kernel(Q, K, V, WQ, WK, n_q, n_kv, META: tl.constexpr):
    # Everything but the row counts is a compile-time constant: one tuple
    # keeps the per-launch argument handling short, and the row counts stay
    # run-time values (with do_not_specialize so Triton does not also key
    # the cache on "equals 1" / "divisible by 16"). Deriving both the row
    # and block counts from the token count in the kernel instead runs
    # 5-8% slower at 4K-16K tokens.
    HQ: tl.constexpr = META[0]
    HK: tl.constexpr = META[1]
    D: tl.constexpr = META[2]
    BD: tl.constexpr = META[3]
    R: tl.constexpr = META[4]
    SQ: tl.constexpr = META[5]
    SK: tl.constexpr = META[6]
    SV: tl.constexpr = META[7]
    WQS: tl.constexpr = META[8]
    WKS: tl.constexpr = META[9]
    EPS: tl.constexpr = META[10]
    KV: tl.constexpr = META[11]
    BF16: tl.constexpr = META[12]
    p = tl.program_id(0)
    blocks_q = (n_q + R - 1) // R
    blocks_kv = (n_kv + R - 1) // R
    if p < blocks_q:
        _norm_rows(Q, WQ, p, n_q, SQ, WQS, EPS, HQ, D, BD, R, True, BF16)
    elif KV and p < blocks_q + blocks_kv:
        p -= blocks_q
        _norm_rows(K, WK, p, n_kv, SK, WKS, EPS, HK, D, BD, R, True, BF16)
    elif KV:
        p -= blocks_q + blocks_kv
        _norm_rows(V, WK, p, n_kv, SV, 0, EPS, HK, D, BD, R, False, BF16)


def gemma_qkv_rmsnorm(
    q, k, v, q_weight, k_weight, num_q_heads, num_kv_heads, head_dim, eps
):
    kv = k is not None and v is not None and num_kv_heads > 0
    qs = q.stride()
    ks = k.stride() if kv else (0, 1)
    vs = v.stride() if kv else (0, 1)
    bd = 1 << (head_dim - 1).bit_length()
    row_bytes = bd * q.element_size()
    if row_bytes > _WAVE_BYTES or qs[-1] != 1 or ks[-1] != 1 or vs[-1] != 1:
        return _generic(
            q,
            k,
            v,
            q_weight,
            k_weight,
            num_q_heads,
            num_kv_heads,
            head_dim,
            eps,
        )
    m = q.shape[0]
    if m == 0:
        return q, k, v
    rows = _WAVE_BYTES // row_bytes
    n_q = m * num_q_heads
    n_kv = m * num_kv_heads if kv else 0
    blocks_q = (n_q + rows - 1) // rows
    blocks_kv = (n_kv + rows - 1) // rows
    bf16 = bool(
        eps == eps
        and q.dtype == q_weight.dtype == torch.bfloat16
        and (not kv or k.dtype == v.dtype == k_weight.dtype == torch.bfloat16)
    )
    meta = (
        num_q_heads,
        num_kv_heads if kv else 1,
        head_dim,
        bd,
        rows,
        qs[0],
        ks[0],
        vs[0],
        q_weight.stride(0),
        k_weight.stride(0) if kv else 0,
        eps,
        kv,
        bf16,
    )
    _qkv_rmsnorm_kernel.run(
        q,
        k if kv else q,
        v if kv else q,
        q_weight,
        k_weight if kv else q_weight,
        n_q,
        n_kv,
        meta,
        grid=(blocks_q + 2 * blocks_kv,),
        warmup=False,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q, k, v


__all__ = ["gemma_qkv_rmsnorm"]

# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(
    A,
    B,
    C,
    OFFS,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    E,
    EP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EDGE: tl.constexpr,
):
    pid = tl.program_id(0)
    ei = tl.arange(0, EP)
    exp = ei < E
    lo = tl.load(OFFS + tl.minimum(ei, E), exp, 0)
    hi = tl.load(OFFS + tl.minimum(ei + 1, E), exp, 0)
    nb = tl.where(exp, tl.cdiv(tl.maximum(hi - lo, 0), BM), 0)
    end = tl.cumsum(nb, 0)
    at = (pid >= end - nb) & (pid < end) & exp
    total = tl.sum(nb, 0)
    head = tl.load(OFFS)
    tail = tl.load(OFFS + E)
    tail_blocks = tl.cdiv(M - tail, BM)
    head_blocks = tl.cdiv(head, BM)
    tail_task = (pid >= total) & (pid < total + tail_blocks)
    head_task = (pid >= total + tail_blocks) & (
        pid < total + tail_blocks + head_blocks
    )
    seg = tl.where(
        pid < total,
        tl.sum(tl.where(at, ei, 0), 0),
        tl.where(tail_task, E, tl.where(head_task, E + 1, E + 2)),
    )
    start = tl.sum(tl.where(at, lo + (pid - end + nb) * BM, 0), 0)
    start = tl.where(
        tail_task,
        tail + (pid - total) * BM,
        tl.where(head_task, (pid - total - tail_blocks) * BM, start),
    )
    stop = tl.sum(tl.where(at, hi, 0), 0)
    stop = tl.where(tail_task, M, tl.where(head_task, head, stop))
    if seg <= E + 1:
        r = start + tl.arange(0, BM)
        rows = r < stop
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        if seg < E:
            k = tl.arange(0, BK)
            ap = A + r[:, None] * K + k[None, :]
            bp = B + (seg * N + n[None, :]) * K + k[:, None]
            if EDGE:
                cols = n < N
                for i in range(tl.cdiv(K, BK)):
                    kk = i * BK + k < K
                    av = tl.load(ap, rows[:, None] & kk[None, :], 0)
                    bv = tl.load(bp, cols[None, :] & kk[:, None], 0)
                    acc = tl.dot(av, bv, acc)
                    ap += BK
                    bp += BK
            else:
                for i in range(K // BK):
                    acc = tl.dot(
                        tl.load(ap, rows[:, None], 0), tl.load(bp), acc
                    )
                    ap += BK
                    bp += BK
        mask = rows[:, None]
        if EDGE:
            mask = mask & (n[None, :] < N)
        tl.store(C + r[:, None] * N + n[None, :], acc, mask)


def grouped_gemm(
    a,
    b,
    num_experts,
    num_tokens_per_expert,
    expert_token_offs,
    expert_block_offs,
    expert_block_schedule,
):
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    per = m // num_experts
    if m < 2048 and k >= 1024:
        bm = 16 if per <= 12 else 32 if per <= 64 else 64
        bn = 128 if n >= 512 else 64 if m * n >= 1 << 16 else 32
        bn = max(16, min(bn, triton.next_power_of_2(n)))
        bk = 128
        _gemm[(triton.cdiv(m, bm) + num_experts + 2, triton.cdiv(n, bn))](
            a,
            b,
            out,
            expert_token_offs,
            m,
            n,
            k,
            num_experts,
            triton.next_power_of_2(num_experts),
            bm,
            bn,
            bk,
            n % bn != 0 or k % bk != 0,
            num_warps=4,
            num_stages=3,
        )
        return out
    bm = 16 if per <= 12 else 32 if per <= 64 else 64
    bn = 128 if n >= 512 else 64 if m * n >= 1 << 16 else 32
    bk = 128 if k >= 1024 and per <= 64 else 64
    w, s = 4, 3
    bn = max(16, min(bn, triton.next_power_of_2(n)))
    bk = max(16, min(bk, triton.next_power_of_2(k)))
    while (bm + bn) * bk > 16384:
        if bk > 32:
            bk //= 2
        else:
            bn //= 2
    _gemm[(triton.cdiv(m, bm) + num_experts + 2, triton.cdiv(n, bn))](
        a,
        b,
        out,
        expert_token_offs,
        m,
        n,
        k,
        num_experts,
        triton.next_power_of_2(num_experts),
        bm,
        bn,
        bk,
        n % bn != 0 or k % bk != 0,
        num_warps=w,
        num_stages=s,
    )
    return out


__all__ = ["grouped_gemm"]

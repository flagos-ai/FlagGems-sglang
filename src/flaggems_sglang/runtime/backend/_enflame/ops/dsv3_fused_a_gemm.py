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
def _fused_a_gemm(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    m = tl.arange(0, BM)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        kk = start * BK + k
        if K % BK == 0:
            if N % BN == 0:
                w = tl.load(B + n[:, None] * B1 + kk[None, :] * B0)
            else:
                w = tl.load(
                    B + n[:, None] * B1 + kk[None, :] * B0,
                    n[:, None] < N,
                    0,
                )
            if M == BM:
                a = tl.load(A + m[:, None] * A0 + kk[None, :] * A1)
            else:
                a = tl.load(
                    A + m[:, None] * A0 + kk[None, :] * A1,
                    m[:, None] < M,
                    0,
                )
        else:
            kmask = kk < K
            if N % BN == 0:
                w = tl.load(
                    B + n[:, None] * B1 + kk[None, :] * B0,
                    kmask[None, :],
                    0,
                )
            else:
                w = tl.load(
                    B + n[:, None] * B1 + kk[None, :] * B0,
                    kmask[None, :] & (n[:, None] < N),
                    0,
                )
            if M == BM:
                a = tl.load(
                    A + m[:, None] * A0 + kk[None, :] * A1,
                    kmask[None, :],
                    0,
                )
            else:
                a = tl.load(
                    A + m[:, None] * A0 + kk[None, :] * A1,
                    kmask[None, :] & (m[:, None] < M),
                    0,
                )
        acc = tl.dot(a, tl.trans(w, 1, 0), acc, input_precision="ieee")
    if M == BM:
        if N % BN == 0:
            tl.store(C + m[:, None] * N + n[None, :], acc)
        else:
            tl.store(C + m[:, None] * N + n[None, :], acc, n[None, :] < N)
    else:
        if N % BN == 0:
            tl.store(C + m[:, None] * N + n[None, :], acc, m[:, None] < M)
        else:
            tl.store(
                C + m[:, None] * N + n[None, :],
                acc,
                (m[:, None] < M) & (n[None, :] < N),
            )


def dsv3_fused_a_gemm(mat_a, mat_b):
    m, k = mat_a.shape
    n = mat_b.shape[1]
    out = torch.empty((m, n), dtype=mat_a.dtype, device=mat_a.device)
    strides = (*mat_a.stride(), *mat_b.stride())
    if m <= 16 and (m & (m - 1)) == 0:
        bm = max(2, m)
    else:
        bm = 16
    bn = 64
    bk = 1024
    _fused_a_gemm.run(
        mat_a,
        mat_b,
        out,
        m,
        n,
        k,
        *strides,
        bm,
        bn,
        bk,
        grid=(triton.cdiv(n, bn),),
        warmup=False,
        num_warps=1,
        num_stages=1,
    )
    return out


__all__ = ["dsv3_fused_a_gemm"]

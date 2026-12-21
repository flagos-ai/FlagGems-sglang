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
def _awq_dequant_kernel(
    Q,
    S,
    Z,
    OUT,
    N,
    G,
    QK,
    QN,
    SG,
    SN,
    ZG,
    ZN,
    TOTAL,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(TOTAL, BLOCK)
    for blk in tl.range(pid, num_blocks, num_progs):
        i = blk * BLOCK + tl.arange(0, BLOCK)
        mask = i < TOTAL
        r = i // N
        c = i % N
        word = c // 8
        nib = c % 8
        group = r // G
        sh = (nib & 1) * 16 + (nib & 6) * 2
        q = tl.load(Q + r * QK + word * QN, mask=mask, other=0)
        z = tl.load(Z + group * ZG + word * ZN, mask=mask, other=0)
        s = tl.load(S + group * SG + c * SN, mask=mask, other=0.0).to(
            tl.float32
        )
        w = (
            ((q >> sh) & 15).to(tl.float32) - ((z >> sh) & 15).to(tl.float32)
        ) * s
        tl.store(OUT + i, w, mask=mask)


@triton.jit
def _awq_gemm_kernel(
    A,
    W,
    OUT,
    M,
    N,
    K,
    AK0,
    AK1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    num_tiles = tl.cdiv(M, BM) * num_n
    num_progs = tl.num_programs(0)
    for tile in tl.range(pid, num_tiles, num_progs):
        tile_m = tile // num_n
        tile_n = tile % num_n
        rm = tile_m * BM + tl.arange(0, BM)
        rn = tile_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            a = tl.load(
                A + rm[:, None] * AK0 + rk[None, :] * AK1,
                mask=(rm[:, None] < M) & (rk[None, :] < K),
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                W + rk[:, None] * N + rn[None, :],
                mask=(rk[:, None] < K) & (rn[None, :] < N),
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(
            OUT + rm[:, None] * N + rn[None, :],
            acc,
            mask=(rm[:, None] < M) & (rn[None, :] < N),
        )


def awq_gemm(input, qweight, scales, qzeros, split_k_iters):
    m, k = input.shape
    n = qweight.shape[1] * 8
    out = torch.empty((m, n), device=input.device, dtype=torch.float32)
    num_groups = scales.shape[0]
    if m == 0 or n == 0 or k == 0 or num_groups == 0:
        return out

    group_size = k // num_groups
    w = torch.empty((k, n), device=input.device, dtype=torch.float32)
    total = k * n
    block = 1024
    dequant_grid = (min(triton.cdiv(total, block), 65535),)
    qk, qn = qweight.stride()
    sg, sn = scales.stride()
    zg, zn = qzeros.stride()
    _awq_dequant_kernel[dequant_grid](
        qweight,
        scales,
        qzeros,
        w,
        n,
        group_size,
        qk,
        qn,
        sg,
        sn,
        zg,
        zn,
        total,
        BLOCK=block,
        num_warps=4,
    )

    bm = max(16, min(64, triton.next_power_of_2(m)))
    bn = max(16, min(64, triton.next_power_of_2(n)))
    bk = max(16, min(64, triton.next_power_of_2(k)))
    num_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    gemm_grid = (min(num_tiles, 65535),)
    _awq_gemm_kernel[gemm_grid](
        input,
        w,
        out,
        m,
        n,
        k,
        input.stride(0),
        input.stride(1),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=4,
    )
    return out


__all__ = ["awq_gemm"]

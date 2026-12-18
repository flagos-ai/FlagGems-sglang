# SPDX-License-Identifier: Apache-2.0

"""BF16 batch-32 MoE router projection for the MUSA MP31 backend."""

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def glm52_router_mm_tme(A_DESC, W_DESC, OUT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, SPLIT: tl.constexpr):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    part = tl.program_id(2)
    a = tle.gpu.alloc((BM, BK), tl.bfloat16)
    w = tle.gpu.alloc((BN, BK), tl.bfloat16)
    a_ready = tle.gpu.alloc_barrier(expect_bytes=2 * BM * BK)
    w_ready = tle.gpu.alloc_barrier(expect_bytes=2 * BN * BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // SPLIT // BK):
        k = part * (K // SPLIT) + i * BK
        tle.gpu.copy(A_DESC, a, (BM, BK), (row, k), barrier=a_ready)
        tle.gpu.copy(W_DESC, w, (BN, BK), (col, k), barrier=w_ready)
        tle.gpu.barrier_wait(a_ready, phaseIdx=i)
        tle.gpu.barrier_wait(w_ready, phaseIdx=i)
        acc = tle.gpu.wgmma(a, w, acc, trans_b=True)
        acc = tle.gpu.wgmma_wait(0, acc)
    rows = row + tl.arange(0, BM)
    cols = col + tl.arange(0, BN)
    tl.store(OUT + (part * M + rows[:, None]) * N + cols[None, :], acc)


@triton.jit
def glm52_router_mm_reduce(PARTIAL, C, SIZE: tl.constexpr, SPLIT: tl.constexpr,
                          PARTS: tl.constexpr, BLOCK: tl.constexpr):
    elements = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    part = tl.arange(0, PARTS)
    values = tl.load(PARTIAL + part[:, None] * SIZE + elements[None, :], part[:, None] < SPLIT, other=0)
    tl.store(C + elements, tl.sum(values, axis=0))


def glm52_router_mm(a, b):
    """Project contiguous BF16 [32, 6144] with a transposed [256, 6144] weight."""
    m, n, k = 32, 256, 6144
    tile_m, tile_n, tile_k, split = 32, 32, 128, 16
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    partial = torch.empty((split, m, n), dtype=torch.float32, device=a.device)
    left = TensorDescriptor.from_tensor(a, [tile_m, tile_k])
    right = TensorDescriptor.from_tensor(b.T, [tile_n, tile_k])
    grid = (m // tile_m, n // tile_n, split)
    glm52_router_mm_tme[grid](left, right, partial, tile_m, tile_n, tile_k, m, n, k, split,
                             num_warps=4, num_stages=1)
    glm52_router_mm_reduce[(m * n // 128,)](partial, out, m * n, split, split, 128, num_warps=4)
    return out

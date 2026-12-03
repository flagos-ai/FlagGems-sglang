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

"""fused_moe_gemm -- grouped GEMM for the SGLang fused-MoE expert path
(Huawei Ascend NPU specialization).

Computes ``C[t, s, :] = A[t, :] @ B[topk_ids[t, s], :, :].T * topk_weights[t, s]``
for every (token, expert-slot) pair -- the "up" GEMM of fused MoE, one expert
matrix per slot.

Design (measured on 910B4):

* Slots are grouped per expert with ``moe_align``-style block padding, then a
  plain ``tl.dot`` GEMM runs per (padded M-block, N-block).  The previous
  kernel kept a 1-D accumulator per (route, N-block) and computed the K
  reduction with ``tl.sum(a[:, None] * b)`` -- a vector-core GEMV, ~0.8-0.9x
  of the aclnn reference at prefill sizes.  The aligned dot kernel is
  3-14x faster (e.g. [4096, 4096] route count: 490 ms -> 34 ms).
* BLOCK_M must be >= 32 for ``tl.dot`` on Ascend: 16-wide tiles compile
  and usually pass but produce wrong results on some launches (observed
  flaky output across identical runs).  The M blocks, the expert ids and
  the sort padding all use the SAME block size so a block never spans two
  experts.
* The A row for slot ``j`` is token ``j // top_k`` (slots of one token share
  the A row) and is loaded via the clamped slot-derived token index, so no
  masked load sits on the dot path.  The N tail must stay masked on the
  store: an unmasked BLOCK_N-wide store past row end spills into the next
  C row (row-major) and clobbers whichever program writes it last.
* Sentinel rows (expert-group padding) clamp to the last token and write
  into padded C rows that the consumer ignores -- unmasked loads/stores
  keep the whole loop affine.
"""

import torch
import triton
import triton.language as tl

__all__ = ["fused_moe_gemm"]

# M-block / N-block / K-block for the dot kernel.  BM=32/BN=128/BK=128 was
# the best of the swept set at every benchmark size (2.6 / 5.5 / 34 ms at
# 128 / 1024 / 8192 routes); BM=16 halves the tile without helping.
_BLOCK_M = 32
_BLOCK_N = 128
_BLOCK_K = 128

# Below this route count the align pass (argsort + searchsorted + several
# small kernels) costs more than it saves and the old per-route GEMV kernel
# -- one vector program per (route, N-block), no align -- is faster.
# Measured crossover: 16 routes 0.46x with the dot path, 1.4x with the GEMV;
# 64 routes 3.1x with the dot path.
_GEMV_MAX_ROUTES = 32


@triton.jit
def _gemv_kernel(
    A_ptr,
    B_ptr,
    Out_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    num_routes,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_out_t,
    stride_out_j,
    stride_out_n,
    top_k: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tasks = num_routes * num_pid_n

    for task in tl.range(program_id, num_tasks, num_programs):
        route = task // num_pid_n
        pid_n = task % num_pid_n
        token = route // top_k
        slot = route % top_k
        expert_id = tl.load(topk_ids_ptr + route).to(tl.int64)
        routing_weight = tl.load(topk_weights_ptr + route).to(tl.float32)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        accumulator = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k_start in tl.range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                A_ptr
                + token.to(tl.int64) * stride_am
                + offs_k.to(tl.int64) * stride_ak,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                B_ptr
                + expert_id * stride_be
                + offs_n[None, :].to(tl.int64) * stride_bn
                + offs_k[:, None].to(tl.int64) * stride_bk,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            accumulator += tl.sum(a[:, None] * b, axis=0)

        tl.store(
            Out_ptr
            + token.to(tl.int64) * stride_out_t
            + slot.to(tl.int64) * stride_out_j
            + offs_n.to(tl.int64) * stride_out_n,
            accumulator * routing_weight,
            mask=n_mask,
        )


@triton.jit
def _moe_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    W_ptr,
    STP_ptr,
    EID_ptr,
    NPAD_ptr,
    K,
    N,
    NREAL,
    TOPK,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    npn = tl.cdiv(N, BLOCK_N)
    pid_m = pid // npn
    pid_n = pid % npn
    npad = tl.load(NPAD_ptr)
    start = pid_m * BLOCK_M
    if start < npad:
        e = tl.load(EID_ptr + pid_m).to(tl.int64)
        offs_m = start + tl.arange(0, BLOCK_M)
        j = tl.load(STP_ptr + offs_m)
        # Sentinel rows clamp to a valid token; their outputs land in
        # padded C rows the consumer never reads.
        tok = tl.minimum(j, NREAL - 1) // TOPK
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_k = tl.arange(0, BLOCK_K)
        a_off = tok.to(tl.int64) * K
        b_off = e * N * K + offs_n[:, None].to(tl.int64) * K
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(A_ptr + a_off[:, None] + (k + offs_k)[None, :])
            b = tl.load(
                B_ptr + b_off + (k + offs_k)[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc += tl.dot(a, tl.trans(b))
        w = tl.load(W_ptr + tl.minimum(j, NREAL - 1)).to(tl.float32)
        res = (acc * w[:, None]).to(C_ptr.dtype.element_ty)
        tl.store(
            C_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            res,
            mask=n_mask[None, :],
        )


def _moe_align(topk_ids, block_size, num_experts):
    """Group slots by expert, padding each group to whole M-blocks.

    Returns ``(sorted_slot_ids, expert_ids, num_padded, maxpad)`` where
    ``sorted_slot_ids[r]`` is the slot occupying padded row ``r`` (sentinel
    ``num_slots`` beyond the live rows) and ``expert_ids`` holds one expert
    per M-block.
    """
    flat = topk_ids.flatten().to(torch.int64)
    n = flat.numel()
    counts = torch.bincount(flat, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    off = torch.zeros(num_experts + 1, dtype=torch.int64, device=flat.device)
    off[1:] = torch.cumsum(padded, 0)
    order = torch.argsort(flat, stable=True)
    starts = torch.searchsorted(
        flat[order],
        torch.arange(num_experts, device=flat.device, dtype=torch.int64),
    )
    rank = torch.arange(n, device=flat.device) - starts[flat[order]]
    dest = off[:-1][flat[order]] + rank
    maxpad = int(off[-1].item())
    sorted_ids = torch.full(
        (maxpad,), n, dtype=torch.int32, device=flat.device
    )
    sorted_ids[dest] = order.to(torch.int32)
    eid = torch.repeat_interleave(
        torch.arange(num_experts, device=flat.device), (padded // block_size)
    ).to(torch.int32)
    if eid.numel() == 0:
        eid = torch.zeros(1, dtype=torch.int32, device=flat.device)
    npad = torch.tensor([maxpad], dtype=torch.int32, device=flat.device)
    return sorted_ids, eid.contiguous(), npad, maxpad


def fused_moe_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Grouped expert GEMM: out[t, s, n] = A[t, :] @ B[e, n, :] * w[t, s]."""
    T, K = A.shape
    _, N, K_b = B.shape
    assert K == K_b

    topk_weights_work = topk_weights.contiguous().reshape(-1)
    topk_ids_work = topk_ids.to(torch.int32).contiguous().reshape(-1)

    if T * top_k <= _GEMV_MAX_ROUTES:
        output = torch.empty((T, top_k, N), dtype=A.dtype, device=A.device)
        block_n = 64
        block_k = 32
        num_tasks = T * top_k * triton.cdiv(N, block_n)
        num_programs = min(32, num_tasks)
        _gemv_kernel[(num_programs, 1, 1)](
            A,
            B,
            output,
            topk_weights_work,
            topk_ids_work,
            T * top_k,
            K,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            top_k=top_k,
            N=N,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return output

    bm = max(32, min(_BLOCK_M, triton.next_power_of_2(top_k)))
    sorted_ids, expert_ids, npad, maxpad = _moe_align(
        topk_ids_work, bm, int(B.shape[0])
    )

    # C is the padded row layout; callers index [t * top_k + s] through the
    # rank of that slot, which equals its padded row because rows inside an
    # expert group keep the stable-argsort order of the original slots.
    output = torch.empty(
        (maxpad, N),
        dtype=A.dtype,
        device=A.device,
    )

    num_pid_m = triton.cdiv(maxpad, bm)
    num_pid_n = triton.cdiv(N, _BLOCK_N)
    _moe_gemm_kernel[(num_pid_m * num_pid_n,)](
        A,
        B,
        output,
        topk_weights_work,
        sorted_ids,
        expert_ids,
        npad,
        K,
        N,
        T * top_k,
        top_k,
        BLOCK_M=bm,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=8,
        num_stages=2,
    )
    # Scatter padded rows back to slot order: row r holds slot
    # sorted_ids[r], and the contract is out[t, s] = slot t * top_k + s.
    n_real = T * top_k
    out = torch.empty(
        (n_real, N),
        dtype=A.dtype,
        device=A.device,
    )
    live = sorted_ids < n_real
    out[sorted_ids[live].long()] = output[:maxpad][live]
    return out.view(T, top_k, N)

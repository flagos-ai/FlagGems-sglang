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

Computes
``C[t, s, :] = A[t, :] @ B[topk_ids[t, s], :, :].T * topk_weights[t, s]``
for every (token, expert-slot) pair -- the "up" GEMM of fused MoE, one expert
matrix per slot.

Design (measured on 910B4): two kernels, picked per call by
:func:`_use_gemv` from an estimated-cost comparison.

* ``_gemv_kernel`` -- a vector-core GEMV: one program per (route, N-block)
  keeps a ``BLOCK_N`` accumulator and reduces over K, which is the
  contiguous axis of ``B[e]``.  It needs no routing pre-pass, so the whole
  call is a single kernel launch (~2-3 us floor).  For small total work
  (``routes * N * K``) that launch floor plus one pass over the touched
  ``B`` rows beats any aligned GEMM -- e.g. 34 routes at K=N=128: 6 us vs
  422 us for the dot path.
* ``_moe_gemm_kernel`` -- ``moe_align``-style per-expert block padding and a
  cube-unit ``tl.dot`` GEMM, ``BLOCK_M=32`` rows per expert group.  It costs
  a routing pre-pass that is nearly constant for small route counts
  (~0.2-0.3 ms, dominated by a handful of small torch kernels) plus
  (routes padded up to ``num_experts * BLOCK_M`` rows) of GEMM, but its
  large-K tiles run several times faster per padded row than the GEMV, so
  it wins once the GEMM is large -- at 128+ routes and K=N=4096 it is 3-14x
  faster than the aclnn reference.  The pre-pass is what keeps it from
  being competitive below ~100 routes even when the GEMM itself would be
  cheap, hence the two-kernel dispatch.

Invariants shared by both paths:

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
* Sentinel rows (expert-group padding) clamp to the last token and are
  masked off on the store, so they neither read nor write out of bounds.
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

# GEMV tiles.  Reducing over the contiguous K axis with BN=128/BK=128 is
# ~2x the throughput of the older BN=64/BK=32 row-major layout, at every
# size from 3 routes to 8192 (measured 3 / 6 / 87 / 944 us at
# (routes, K=N) = (2, 128) / (34, 128) / (2, 4096) / (34, 4096)).
_GEMV_BLOCK_N = 128
_GEMV_BLOCK_K = 128

# Ascend 910B4: 48 vector cores.  The GEMV grid is capped at one program
# per core; extra programs only add waves.
_VECTOR_CORES = 48

# --- dispatch cost model (microseconds on 910B4) -------------------------
# Both expressions are fitted to a 69-point sweep of the two kernels measured
# separately with ``triton.backends.ascend.testing.do_bench_npu`` (routes
# 2..8192, K and N in 64..4096, E in 2..32, top_k 1..4).  On that sweep the
# fitted pair picks the faster kernel at every point.

# GEMV: one launch plus a single streaming pass over routes*N*K elements.
_GEMV_LAUNCH_US = 2.0
_GEMV_THROUGHPUT = 3.5e5  # elements/us of bf16 A/B traffic

# Aligned dot path: the routing pre-pass, then the cube GEMM.
_ALIGN_BASE_US = 140.0
_ALIGN_PER_SLOT_US = 0.10
_DOT_LAUNCH_US = 30.0
_DOT_MAC_RATE = 2.5e6  # bf16 MACs/us for a fully occupied cube pipeline
_DOT_PROG_HALF = 250.0  # program count at half the peak cube rate
_DOT_N_EXP = 0.2  # wide-N tiles overlap better than tall-K ones
# The dot path also pays a fixed alignment pre-pass, so on a near-tie it is
# the riskier choice (a misjudged align cost cannot be recovered inside the
# GEMM).  Padding its estimate by 25% leaves every measured decision
# unchanged while keeping a margin at the crossover.
_DOT_SAFETY = 1.25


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

        # B[e] is row-major (n, k), so one BLOCK_N x BLOCK_K tile is a
        # contiguous 2-D slab and the reduction runs along the fast axis.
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
                + offs_n[:, None].to(tl.int64) * stride_bn
                + offs_k[None, :].to(tl.int64) * stride_bk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            accumulator += tl.sum(b * a[None, :], axis=1)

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
        # Rows stay in padded slot order: the store is a plain unit-stride
        # block.  Scattering straight to the caller's slot rows instead
        # makes the store gather/scatter and costs ~10x more (measured
        # 16.8 -> 0.57 ms at 1024 routes), so the row permutation is done
        # afterwards as one contiguous gather.
        tl.store(
            C_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            res,
            mask=n_mask[None, :],
        )


def _moe_align(topk_ids, block_size, num_experts, num_rows=None):
    """Group slots by expert, padding each group to whole M-blocks.

    Returns ``(sorted_slot_ids, expert_ids, num_padded, maxpad)`` where
    ``sorted_slot_ids[r]`` is the slot occupying padded row ``r`` (sentinel
    ``num_rows`` beyond the live rows) and ``expert_ids`` holds one expert
    per M-block.

    Ascend runs ``argsort`` for int32/int64 on AiCpu; the keys are expert
    ids (< 2**24), so sorting them as float32 is exact, moves the sort to
    AiCore, and is much faster (measured 276 -> 237 us at 34 routes,
    440 -> 309 us at 1024 routes, 1471 -> 654 us at 8192 routes) for
    bit-identical ``sorted_ids`` / ``expert_ids`` / ``npad``.
    """
    n = topk_ids.numel()
    flat = topk_ids.flatten()
    if num_rows is None:
        num_rows = n
    ids32 = flat.to(torch.int32)
    counts = torch.bincount(flat.to(torch.int64), minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    off = torch.zeros(num_experts + 1, dtype=torch.int64, device=flat.device)
    off[1:] = torch.cumsum(padded, 0)
    keys = ids32.to(torch.float32)
    order = torch.argsort(keys, stable=True)
    sorted_keys = keys[order]
    starts = torch.searchsorted(
        sorted_keys,
        torch.arange(num_experts, device=flat.device, dtype=torch.float32),
    )
    rank = torch.arange(n, device=flat.device) - starts[sorted_keys.long()]
    grouped = ids32[order].long()
    dest = off[:-1][grouped] + rank
    maxpad = int(off[-1].item())
    sorted_ids = torch.full(
        (maxpad,), num_rows, dtype=torch.int32, device=flat.device
    )
    sorted_ids[dest] = order.to(torch.int32)
    eid = torch.repeat_interleave(
        torch.arange(num_experts, device=flat.device), (padded // block_size)
    ).to(torch.int32)
    if eid.numel() == 0:
        eid = torch.zeros(1, dtype=torch.int32, device=flat.device)
    npad = torch.tensor([maxpad], dtype=torch.int32, device=flat.device)
    return sorted_ids, eid.contiguous(), npad, maxpad


def _gemv_cost(routes, N, K):
    """Estimated GEMV time (us): one streaming pass over routes*N*K elements.

    The kernel has no routing pre-pass, so its whole cost is one launch plus
    that pass; both terms are fitted on 910B4.
    """
    return _GEMV_LAUNCH_US + (routes * N * K) / _GEMV_THROUGHPUT


def _dot_cost(routes, num_experts, N, K, block_m):
    """Estimated time (us) of ``_moe_align`` + ``_moe_gemm_kernel``.

    * align: ~constant plus a per-slot term.  The pad bound uses the
      worst-case layout, so the router's choices -- which the dispatcher
      cannot see -- never change the decision.
    * the cube GEMM: ``npad * N * K / rate`` over the padded row count.
      ``rate`` rises with the program count (tail waves are perfectly
      overlapped up to ~250 programs), which is what makes wide-N shapes
      favour the dot path much earlier than tall-K ones.
    """
    npad_ub = -(-(routes + num_experts * (block_m - 1)) // block_m) * block_m
    progs = (-(-npad_ub // block_m)) * (-(-N // _BLOCK_N))
    rate = (
        _DOT_MAC_RATE
        * (N / 4096.0) ** _DOT_N_EXP
        * progs
        / (progs + _DOT_PROG_HALF)
    )
    gemm = _DOT_LAUNCH_US + npad_ub * N * K / rate
    return _DOT_SAFETY * (_ALIGN_BASE_US + _ALIGN_PER_SLOT_US * routes + gemm)


def _use_gemv(routes, num_experts, N, K):
    """Pick the per-route GEMV (no routing pre-pass) over the aligned dot."""
    # Every M-block is 32 rows wide (``_block_m_for`` clamps at 32), so the
    # padding bound does not depend on top_k.
    return _gemv_cost(routes, N, K) < _dot_cost(routes, num_experts, N, K, 32)


def _block_m_for(top_k):
    return max(32, min(_BLOCK_M, triton.next_power_of_2(top_k)))


def fused_moe_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Grouped expert GEMM: out[t, s, n] = A[t, :] @ B[e, n, :] * w[t, s]."""
    T, K = A.shape
    num_experts, N, K_b = B.shape
    assert K == K_b

    routes = T * top_k
    topk_weights_work = topk_weights.contiguous().reshape(-1)
    topk_ids_work = topk_ids.to(torch.int32).contiguous().reshape(-1)

    if _use_gemv(routes, num_experts, N, K):
        output = torch.empty((T, top_k, N), dtype=A.dtype, device=A.device)
        num_tasks = routes * triton.cdiv(N, _GEMV_BLOCK_N)
        num_programs = min(_VECTOR_CORES, num_tasks)
        _gemv_kernel[(num_programs, 1, 1)](
            A,
            B,
            output,
            topk_weights_work,
            topk_ids_work,
            routes,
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
            BLOCK_N=_GEMV_BLOCK_N,
            BLOCK_K=_GEMV_BLOCK_K,
            num_warps=8,
            num_stages=2,
        )
        return output

    bm = _block_m_for(top_k)
    sorted_ids, expert_ids, npad, maxpad = _moe_align(
        topk_ids_work, bm, num_experts, num_rows=routes
    )
    # C is the padded row layout; padded rows hold slots in stable-argsort
    # order, so the final permutation back to slot order is one contiguous
    # gather (see the store comment in ``_moe_gemm_kernel``).
    padded_out = torch.empty((maxpad, N), dtype=A.dtype, device=A.device)

    num_pid_m = triton.cdiv(maxpad, bm)
    num_pid_n = triton.cdiv(N, _BLOCK_N)
    _moe_gemm_kernel[(num_pid_m * num_pid_n,)](
        A,
        B,
        padded_out,
        topk_weights_work,
        sorted_ids,
        expert_ids,
        npad,
        K,
        N,
        routes,
        top_k,
        BLOCK_M=bm,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=8,
        num_stages=2,
    )
    # Row r holds slot sorted_ids[r]; the contract is out[t, s] = slot
    # t * top_k + s.  Every live slot appears exactly once, so the gather
    # reads each padded row exactly once.
    out = torch.empty((routes, N), dtype=A.dtype, device=A.device)
    live = sorted_ids < routes
    out[sorted_ids[live].long()] = padded_out[:maxpad][live]
    return out.view(T, top_k, N)

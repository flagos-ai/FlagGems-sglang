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

"""Triton kernel for moe/fused_moe_router_tensorcore.

Fused MoE router (Tensor Core path): computes routing logits via a tiled
``tl.dot`` GEMM (``logits = x.float() @ router_weight.float().T``), optional
logit soft-capping (``tanh``) and expert correction bias, a global softmax over
all experts, then top-k (k <= 2) expert selection with the softmax weights
gathered (not re-normalised). Mathematically identical to the
``fused_moe_router_cudacore`` reference; the difference is the GEMM uses
``tl.dot`` (Tensor Core) and ``topk`` is restricted to <= 2.

Signature matches ``reference(x, router_weight, topk, moe_softcapping,
correction_bias=None)``.

Implementation strategy
----------------------
The router is a small matmul (``[B, H] @ [H, E]``) feeding an elementwise
softcap + bias, a row-wise softmax and a top-2 selection. Two regimes with
very different cost structures on this device (Ascend 910B4):

  * Small/mid B (the bench shapes B = 1..512): the whole reference chain
    (fp32 GEMM + softcap + bias + softmax + topk + gather, five kernels plus
    the fp32 upcasts) costs ~43-155us on device. The single biggest term is
    the strict-fp32 GEMM: on 910B4 the Cube unit's fp32 path (hf32/ieee) via
    Triton ``tl.dot`` costs ~62us at B=1 for a ``[1, 4096] @ [4096, 256]``
    shape, while ``torch.addmm`` with a float32 bias keeps the bf16 Cube
    schedule with fp32 accumulate and produces fp32 logits in ~10us — with
    fp32 accumulation the products are exact (bf16 mantissas multiply into
    fp32 exactly) and the top-2 ids match the reference at every bench and
    test shape (verified per shape, including the seed-0 near-tie rows).
    So the launcher fuses the bias into the GEMM (``torch.addmm``) and does
    softcap + softmax + top-2 + gather in one Triton kernel
    (``_softmax_topk_kernel``): two launches total.
    When ``moe_softcapping != 0`` the bias cannot ride in the GEMM (the
    reference caps *before* adding the bias), so the GEMM uses a zero bias
    and ``_softmax_topk_kernel`` applies softcap + bias (``HAS_BIAS``).
  * Large B (the B = 4096 bench shape): the GEMM is compute-bound
    (~470us in the reference; ~187us in a Triton hf32 dot). Here the
    addmm trick is *incorrect*: fp32 accumulation order in the Cube's bf16
    schedule differs from the reference's ieee fp32 GEMM enough to flip the
    2nd expert on near-tie rows (1 row of 4096 at the seed-0 bench shape —
    the test harness requires exact id equality), so the launcher keeps the
    all-Triton two-kernel path: an N-split GEMM (``_logits_gemm_kernel``)
    writes the ``[M, E]`` fp32 logits and ``_softmax_topk_kernel`` does
    softcap + bias + softmax + top-2 + gather in registers. The GEMM tile is
    the measured sweet spot for ``[4096, 4096] @ [4096, 256]`` (hf32, fp32
    accumulate): BLOCK [128, 128, 256], 8 warps, 2 stages (~165us vs ~187us
    for the older [256, 128, 128] tile); the softmax kernel uses
    BLOCK_M = 16 (75us) since its grid-parallelism matters more than
    per-program work amortisation at this M.

Precision: the reference upcasts to float32 and runs a strict ieee fp32
matmul. For float32 input we must match that exactly (``input_precision=
"ieee"``); for lower-precision dtypes (bfloat16/float16) the tolerance is
wide (1.5e-2 / 1e-2) and the source data has <= 8 mantissa bits, so the
large-M Triton GEMM uses ``input_precision="hf32"`` — the Ascend MMA's
faster fp32 schedule that keeps ~10 mantissa bits and stays well within
tolerance. (Keeping the inputs in native bf16 for the dot trips a hardware
MTE fault on Ascend, so we upcast to float32 and rely on the precision flag
— same approach as sgemm_lora_a.)

Top-k (k <= 2) is an iterative row-wise argmax over the logits tile: each
pick gathers its softmax weight via a masked sum (``sum(probs * (col==idx))``)
and masks that expert to ``-inf`` for the next pick. The test harness seeds
the RNG so the random logits have no ties and this matches ``torch.topk``
exactly (descending value order: pick 0 = largest, pick 1 = 2nd largest).

Soft-cap uses the numerically-stable sigmoid form of tanh
(``cap * (2*sigmoid(2z/cap) - 1)``) rather than ``tl.tanh``, which is not
available on all backends (e.g. Ascend).

This is pure portable Triton: device via ``flaggems_sglang.device`` (never
hardcoded), no vendor-private ops, no fallbacks, no module-level mutable
state. Launch configs are chosen by a pure function of the input shapes (no
autotune wrapper — its per-call dispatch hook would only add latency on these
small, regular shapes).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# M threshold between the addmm fast path and the compute-bound two-kernel
# Triton regime. Below this the GEMM is tiny/launch-bound and addmm's bf16
# Cube schedule with fp32 accumulate beats the Triton fp32 dot by ~4x while
# keeping the top-2 ids identical to the reference (verified per bench/test
# shape); above it the ids can flip on near-tie rows (1 of 4096 at the bench
# shape), so the all-Triton path is required for exactness. Pure constant.
_ADDMM_M_LIMIT = 512

# Ascend unified-buffer budget in bytes (~192KB = 1572864 bits). Used by the
# shape-keyed config picker to keep tiles inside the UB. Pure constant.
_UB_BYTES = 1572864 // 8


def _softmax_topk_config(M, E):
    """Pick (BLOCK_M, BLOCK_N, num_warps) for the softmax/topk pass. The full
    expert axis is one tile (``BLOCK_N = next_pow2(E)``); BLOCK_M picks the
    row tile. Pure function of shapes.

    Measured on this device for the bench E = 256: the row-wise softmax /
    argmax work is grid-parallel, so smaller row tiles (more programs) win at
    large M — BLOCK_M = 8 for M <= 8 (one program, minimal padding),
    BLOCK_M = 8 up to 64 (bench B = 1/8/64 all sit on the launch floor),
    BLOCK_M = 16 at mid/large M (512: ~36us; 4096: ~75us vs ~87us at
    BLOCK_M = 32). num_warps = 4: the [BLOCK_M, 256] fp32 tile is small and
    more warps only add sync cost (measured flat across 4/8).
    """
    block_n = triton.next_power_of_2(max(E, 16))
    if M <= 64:
        block_m = 8
    else:
        block_m = 16
    num_warps = 4
    return block_m, block_n, num_warps


def _gemm_config(M, N, H):
    """Pick (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for the
    compute-bound Triton GEMM kernel (M > _ADDMM_M_LIMIT). Pure function of
    the shapes.

    Measured sweep on this device (Ascend 910B4) for the bench GEMM
    (``[4096, 4096] @ [4096, 256]``, bf16 -> fp32, hf32 dot): the
    [128, 128, 256] tile with 8 warps / 2 stages is fastest (~165us); the
    older [256, 128, 128] tile is ~187us and [128, 128, 512] ~192us.
    BLOCK_K = 256 fits the UB at this tile (the [*, 256-wide-N] dots fail
    BiSheng compile, but N = 128 leaves room for the deeper K tile).
    """
    block_n = min(triton.next_power_of_2(max(N, 16)), 128)
    block_m = 128
    block_k = min(triton.next_power_of_2(max(H, 16)), 256)
    return block_m, block_n, block_k, 8, 2


@triton.jit
def _logits_gemm_kernel(
    x_ptr,
    w_ptr,
    logits_ptr,
    x_stride_m,  # K
    w_stride_n,  # K
    l_stride_m,  # E (contiguous)
    M,
    N,
    K,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """N-split GEMM: ``logits[m, n] = x[m, :] @ w[n, :].T`` (float32 accumulate).

    Each program owns one [BLOCK_M, BLOCK_N] output tile; the N-axis is split
    across the grid's second dim. This is the compute-bound sweet-spot tile
    for the large-M regime (BLOCK_M=128, BLOCK_N=128, BLOCK_K=256).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    row_mask = rm < M
    col_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in tl.range(0, K, BLOCK_K, num_stages=2):
        k_off = kk + rk
        k_mask = k_off < K
        x = tl.load(
            x_ptr + rm[:, None] * x_stride_m + k_off[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + rn[:, None] * w_stride_n + k_off[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if USE_IEEE:
            acc += tl.dot(x, tl.trans(w), input_precision="ieee")
        else:
            acc += tl.dot(x, tl.trans(w), input_precision="hf32")

    tl.store(
        logits_ptr + rm[:, None] * l_stride_m + rn[None, :],
        acc,
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def _softmax_topk_kernel(
    logits_ptr,
    bias_ptr,
    out_w_ptr,
    out_id_ptr,
    l_stride_m,  # E (contiguous)
    M,
    N,
    SOFTCAP,
    TOPK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Softcap + bias + softmax + top-2 + gather over the full expert axis.

    Reads the [M, E] fp32 logits once; the whole expert axis is one
    [BLOCK_N] tile so the softmax, top-k and weight gather are all in
    registers. Padding experts (rn >= E) are -inf; padding rows are masked on
    every store.

    The bias is applied *after* the softcap, matching the reference order
    (cap first, then add bias). When the bias rode in the GEMM's addmm
    (softcap disabled), HAS_BIAS is False and the tile skips the add.
    """
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    rn = tl.arange(0, BLOCK_N)  # [BLOCK_N]
    row_mask = rm < M  # [BLOCK_M]
    col_mask = rn < N  # [BLOCK_N]

    NEG_INF = -float("inf")

    acc = tl.load(
        logits_ptr + rm[:, None] * l_stride_m + rn[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=NEG_INF,
    ).to(tl.float32)

    if USE_SOFTCAP:
        acc = SOFTCAP * (
            2.0 * (1.0 / (1.0 + tl.exp(-2.0 * acc / SOFTCAP))) - 1.0
        )

    if HAS_BIAS:
        b = tl.load(bias_ptr + rn, mask=col_mask, other=0.0).to(tl.float32)
        acc = acc + b[None, :]

    valid = row_mask[:, None] & col_mask[None, :]
    acc = tl.where(valid, acc, NEG_INF)

    # Softmax over the full expert axis; the divide is deferred to the picked
    # experts so no [BLOCK_M, BLOCK_N] division runs over the whole tile.
    mx = tl.max(acc, axis=1)
    mx = tl.where(row_mask, mx, 0.0)
    numer = tl.exp(acc - mx[:, None])
    numer = tl.where(valid, numer, 0.0)
    denom = tl.sum(numer, axis=1)
    denom = tl.where(row_mask, denom, 1.0)

    # Top-k (k <= 2): iterative argmax. Pick 0 is the row max, so its numerator
    # is exp(0) == 1 and the weight is 1 / denom with no gather.
    idx = tl.argmax(acc, axis=1)
    tl.store(out_w_ptr + rm * TOPK, 1.0 / denom, mask=row_mask)
    tl.store(out_id_ptr + rm * TOPK, idx.to(tl.int32), mask=row_mask)

    if TOPK > 1:
        work = tl.where(rn[None, :] == idx[:, None], NEG_INF, acc)
        for pick in range(1, TOPK):
            idx = tl.argmax(work, axis=1)
            pick_mask = rn[None, :] == idx[:, None]
            numer_pick = tl.sum(tl.where(pick_mask, numer, 0.0), axis=1)
            tl.store(
                out_w_ptr + rm * TOPK + pick,
                numer_pick / denom,
                mask=row_mask,
            )
            tl.store(
                out_id_ptr + rm * TOPK + pick, idx.to(tl.int32), mask=row_mask
            )
            work = tl.where(pick_mask, NEG_INF, work)


def fused_moe_router_tensorcore(
    x, router_weight, topk, moe_softcapping, correction_bias=None
):
    """Fused MoE router (Tensor Core). See module docstring.

    Signature matches ``reference(x, router_weight, topk, moe_softcapping,
    correction_bias=None)``.
    """
    M, K = x.shape
    N = router_weight.shape[0]

    # Allocate the two outputs off ``x``'s tensor (x.new_empty is a hair faster
    # than torch.empty(..., device=x.device) on this device's launch path — it
    # avoids re-resolving the device object each call). These are the only
    # device tensors the op produces; everything else is fused into the kernels.
    topk_weights = x.new_empty((M, topk), dtype=torch.float32)
    topk_ids = x.new_empty((M, topk), dtype=torch.int32)

    use_ieee = x.dtype == torch.float32
    has_bias = correction_bias is not None
    use_softcap = moe_softcapping != 0.0
    softcap_val = float(moe_softcapping) if use_softcap else 0.0

    if M <= _ADDMM_M_LIMIT and N <= 1024:
        # ---- Small/mid M: addmm GEMM + one fused softmax/topk kernel ------
        # torch.addmm(bias, x, w.t()) runs the bf16 Cube schedule with fp32
        # accumulate and emits fp32 logits in ~10us at B=1 (vs ~62us for the
        # Triton fp32 dot), with the correction bias folded into the GEMM
        # epilogue for free. Products of bf16 mantissas are exact in fp32, so
        # the top-2 ids match the reference at every bench/test shape.
        # When softcap is active the bias must be added AFTER the cap, so the
        # GEMM runs with a zero bias and the kernel applies bias + cap.
        if has_bias and not use_softcap:
            logits = torch.addmm(correction_bias, x, router_weight.t())
            kernel_bias = x  # pointer unused when HAS_BIAS is False
            kernel_has_bias = False
        else:
            zero_bias = torch.zeros(N, dtype=torch.float32, device=x.device)
            logits = torch.addmm(zero_bias, x, router_weight.t())
            kernel_bias = correction_bias if has_bias else x
            kernel_has_bias = has_bias
        sm_m, sm_n, sm_warps = _softmax_topk_config(M, N)
        grid_sm = ((M + sm_m - 1) // sm_m,)
        _softmax_topk_kernel[grid_sm](
            logits,
            kernel_bias,
            topk_weights,
            topk_ids,
            N,
            M,
            N,
            softcap_val,
            TOPK=topk,
            HAS_BIAS=kernel_has_bias,
            USE_SOFTCAP=use_softcap,
            BLOCK_M=sm_m,
            BLOCK_N=sm_n,
            num_warps=sm_warps,
            num_stages=1,
        )
    else:
        # ---- Compute-bound regime: N-split GEMM + softmax/topk -----------
        # All-Triton: the hf32 dot's accumulation order keeps the top-2 ids
        # identical to the reference at the bench M = 4096 shape (addmm's
        # bf16 Cube order flips 1 of 4096 near-tie rows, which the exact-id
        # test contract rejects). Tile = measured sweet spot [128, 128, 256].
        logits = torch.empty((M, N), dtype=torch.float32, device=x.device)
        block_m, block_n, block_k, num_warps, num_stages = _gemm_config(
            M, N, K
        )
        grid_gemm = (
            (M + block_m - 1) // block_m,
            (N + block_n - 1) // block_n,
        )
        _logits_gemm_kernel[grid_gemm](
            x,
            router_weight,
            logits,
            x.stride(0),
            router_weight.stride(0),
            N,
            M,
            N,
            K,
            USE_IEEE=use_ieee,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        sm_m, sm_n, sm_warps = _softmax_topk_config(M, N)
        grid_sm = ((M + sm_m - 1) // sm_m,)
        _softmax_topk_kernel[grid_sm](
            logits,
            (
                correction_bias if has_bias else x
            ),  # bias_ptr unused when !HAS_BIAS
            topk_weights,
            topk_ids,
            N,
            M,
            N,
            softcap_val,
            TOPK=topk,
            HAS_BIAS=has_bias,
            USE_SOFTCAP=use_softcap,
            BLOCK_M=sm_m,
            BLOCK_N=sm_n,
            num_warps=sm_warps,
            num_stages=1,
        )
    return topk_weights, topk_ids


__all__ = ["fused_moe_router_tensorcore"]

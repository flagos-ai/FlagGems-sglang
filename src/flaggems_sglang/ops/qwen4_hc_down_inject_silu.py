# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Fused Split-K HC down+inject projection and scale-SiLU for decode M."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)

__all__ = ["qwen4_hc_down_inject_silu"]


@triton.jit
def _qwen4_hc_down_inject_splitk_kernel(
    a_ptr,
    b_ptr,
    part_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
) -> None:
    """Split-K SQMMA partial matmul [M, K] x [N, K]^T -> [SPLIT_K, M, N]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    m_mask = rm < M
    n_mask = rn < N
    for ko in range(0, k_per_split, BK):
        rk = k_start + ko + tl.arange(0, BK)
        a = tl.load(
            a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak,
            mask=m_mask[:, None],
            other=0.0,
        )
        b = tl.load(
            b_ptr + rn[:, None] * stride_bn + rk[None, :] * stride_bk,
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        part_ptr + pid_k * (M * N) + rm[:, None] * N + rn[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _qwen4_hc_down_inject_reduce_silu_kernel(
    part_ptr,
    act_ptr,
    inj_ptr,
    M,
    LOWRANK: tl.constexpr,
    HC_COUNT: tl.constexpr,
    N_TOTAL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
) -> None:
    """Deterministic Split-K reduction with fused HC scale-SiLU and split."""
    row = tl.program_id(0)
    rn = tl.arange(0, BN)
    n_mask = rn < N_TOTAL
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(0, SPLIT_K):
        acc += tl.load(
            part_ptr + k * (M * N_TOTAL) + row * N_TOTAL + rn,
            mask=n_mask,
            other=0.0,
        )
    dtype: tl.constexpr = act_ptr.dtype.element_ty
    val = acc.to(dtype)
    down_mask = rn < LOWRANK
    scaled = (val.to(tl.float32) / HC_COUNT).to(dtype).to(tl.float32)
    act = (scaled * tl.sigmoid(scaled)).to(dtype)
    tl.store(act_ptr + row * LOWRANK + rn, act, mask=down_mask)
    inj_mask = (rn >= LOWRANK) & (rn < N_TOTAL)
    tl.store(inj_ptr + row * HC_COUNT + (rn - LOWRANK), val, mask=inj_mask)


def _select_split_k(K: int, bk: int) -> int:
    for cand in (20, 16, 10, 8, 4, 2, 1):
        if K % (cand * bk) == 0:
            return cand
    return 1


def qwen4_hc_down_inject_silu(
    normed: torch.Tensor,
    packed_weight: torch.Tensor,
    lowrank: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused HC down+inject linear + scale-SiLU for decode batches."""
    if normed.ndim < 2 or packed_weight.ndim != 2:
        raise ValueError(
            "qwen4_hc_down_inject_silu requires >=2D input and 2D weight"
        )
    if (
        normed.device.type in ("cpu", "meta")
        or packed_weight.device != normed.device
        or normed.dtype not in (torch.bfloat16, torch.float16)
        or packed_weight.dtype != normed.dtype
        or not normed.is_contiguous()
        or not packed_weight.is_contiguous()
    ):
        raise ValueError(
            "qwen4_hc_down_inject_silu requires contiguous accelerator "
            "BF16/FP16 tensors on the same device"
        )
    if lowrank <= 0 or hc_count <= 0:
        raise ValueError("lowrank and hc_count must be positive")
    n_total = lowrank + hc_count
    K = normed.shape[-1]
    if packed_weight.shape != (n_total, K):
        raise ValueError(
            f"packed_weight shape {tuple(packed_weight.shape)} != "
            f"({n_total}, {K})"
        )
    if K % 128 != 0:
        raise ValueError(f"K ({K}) must be divisible by 128")

    lead_shape = normed.shape[:-1]
    normed_2d = normed.reshape(-1, K)
    M = normed_2d.shape[0]
    activated = torch.empty(
        (*lead_shape, lowrank), dtype=normed.dtype, device=normed.device
    )
    injection = torch.empty(
        (*lead_shape, hc_count), dtype=normed.dtype, device=normed.device
    )
    if M == 0:
        return activated, injection

    if M >= 48:
        bm, bn, bk, splitk_warps = 64, 64, 128, 8
    else:
        bm, bn, bk, splitk_warps = 16, 64, 128, 4
    split_k = _select_split_k(K, bk)
    part = torch.empty(
        (split_k, M, n_total), dtype=torch.float32, device=normed.device
    )
    _qwen4_hc_down_inject_splitk_kernel[
        (triton.cdiv(M, bm), triton.cdiv(n_total, bn), split_k)
    ](
        normed_2d,
        packed_weight,
        part,
        M,
        N=n_total,
        K=K,
        stride_am=normed_2d.stride(0),
        stride_ak=normed_2d.stride(1),
        stride_bn=packed_weight.stride(0),
        stride_bk=packed_weight.stride(1),
        BM=bm,
        BN=bn,
        BK=bk,
        SPLIT_K=split_k,
        num_warps=splitk_warps,
        num_stages=1,
    )
    reduce_bn = max(16, triton.next_power_of_2(n_total))
    extra = musa_lowering_options(
        normed.device,
        fp32_vector_width=4,
        lower_dead_tied_register_fences=True,
    )
    _qwen4_hc_down_inject_reduce_silu_kernel[(M,)](
        part,
        activated.reshape(M, lowrank),
        injection.reshape(M, hc_count),
        M,
        LOWRANK=lowrank,
        HC_COUNT=hc_count,
        N_TOTAL=n_total,
        SPLIT_K=split_k,
        BN=reduce_bn,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
        **extra,
    )
    return activated, injection

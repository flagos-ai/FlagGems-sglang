# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Fused expert-sorted gate/up GEMM + SiLU activation for Qwen3.8 Prefill MoE.

Computes ``silu(x @ W_gate^T) * (x @ W_up^T)`` directly into an expert-sorted
contiguous buffer aligned to ``align_m`` (default 128), while simultaneously
building the inverse token permutation and per-row expert index vector required
by downstream grouped down-projection GEMM and unpermute-sum kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)


@triton.jit
def _build_inv_perm_and_m_indices_kernel(
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    inv_perm_ptr,
    m_indices_ptr,
    num_valid_tokens,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    ntp = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= ntp:
        return
    exp_id = tl.load(expert_ids_ptr + pid_m)
    offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tok = tl.load(sorted_ids_ptr + offs)
    valid = tok < num_valid_tokens
    tl.store(m_indices_ptr + offs, tl.where(valid, exp_id, -1))
    tl.store(inv_perm_ptr + tok, offs.to(tl.int32), mask=valid)


@triton.jit
def _qwen4_moe_prefill_g1_silu_80_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    K_dim,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    top_k: tl.constexpr,
    ALIGN_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-waste 64+16 column-split fused gate/up GEMM + SiLU for I=80."""
    pid_m = tl.program_id(0)
    ntp = tl.load(num_tokens_post_padded_ptr)
    offs_token_id = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, 64)
    offs_n1 = 64 + tl.arange(0, 16)
    c_base = c_ptr + offs_token_id[:, None] * stride_cm

    if pid_m * BLOCK_M >= ntp:
        z0 = tl.zeros((BLOCK_M, 64), dtype=tl.bfloat16)
        z1 = tl.zeros((BLOCK_M, 16), dtype=tl.bfloat16)
        tl.store(c_base + offs_n0[None, :] * stride_cn, z0)
        tl.store(c_base + offs_n1[None, :] * stride_cn, z1)
        return

    offs_token = tl.load(sorted_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens
    off_exp = tl.load(expert_ids_ptr + (pid_m * BLOCK_M) // ALIGN_M).to(
        tl.int64
    )

    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = (
        a_ptr
        + (offs_token[:, None] // top_k) * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_base = b_ptr + off_exp * stride_be
    bg0_ptrs = (
        b_base + offs_n0[None, :] * stride_bn + offs_k[:, None] * stride_bk
    )
    bu0_ptrs = bg0_ptrs + 80 * stride_bn
    bg1_ptrs = (
        b_base + offs_n1[None, :] * stride_bn + offs_k[:, None] * stride_bk
    )
    bu1_ptrs = bg1_ptrs + 80 * stride_bn

    ag0 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    au0 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    ag1 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    au1 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

    for k in range(0, tl.cdiv(K_dim, BLOCK_K)):
        k_rem = K_dim - k * BLOCK_K
        km = offs_k < k_rem
        a = tl.load(a_ptrs, mask=token_mask[:, None] & km[None, :], other=0.0)
        bg0 = tl.load(bg0_ptrs, mask=km[:, None], other=0.0)
        bu0 = tl.load(bu0_ptrs, mask=km[:, None], other=0.0)
        bg1 = tl.load(bg1_ptrs, mask=km[:, None], other=0.0)
        bu1 = tl.load(bu1_ptrs, mask=km[:, None], other=0.0)
        ag0 = tl.dot(a, bg0, ag0)
        au0 = tl.dot(a, bu0, au0)
        ag1 = tl.dot(a, bg1, ag1)
        au1 = tl.dot(a, bu1, au1)
        a_ptrs += BLOCK_K * stride_ak
        bg0_ptrs += BLOCK_K * stride_bk
        bu0_ptrs += BLOCK_K * stride_bk
        bg1_ptrs += BLOCK_K * stride_bk
        bu1_ptrs += BLOCK_K * stride_bk

    g0 = ag0.to(tl.bfloat16).to(tl.float32)
    u0 = au0.to(tl.bfloat16).to(tl.float32)
    g1 = ag1.to(tl.bfloat16).to(tl.float32)
    u1 = au1.to(tl.bfloat16).to(tl.float32)
    out0 = tl.where(
        token_mask[:, None], (g0 * tl.sigmoid(g0) * u0).to(tl.bfloat16), 0.0
    ).to(tl.bfloat16)
    out1 = tl.where(
        token_mask[:, None], (g1 * tl.sigmoid(g1) * u1).to(tl.bfloat16), 0.0
    ).to(tl.bfloat16)
    tl.store(c_base + offs_n0[None, :] * stride_cn, out0)
    tl.store(c_base + offs_n1[None, :] * stride_cn, out1)


def qwen4_moe_prefill_g1_silu(
    x: torch.Tensor,
    w1: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    align_m: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused expert-sorted gate/up GEMM + SiLU for Qwen3.8 Prefill MoE.

    Returns ``(d1_act, inv_perm, m_indices)`` where ``d1_act`` has shape
    ``(EM, 80)`` in BF16 with padded rows cleanly zeroed.
    """
    if x.ndim != 2 or w1.ndim != 3:
        raise ValueError("qwen4_moe_prefill_g1_silu expects 2D x and 3D w1")
    if x.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16:
        raise ValueError("qwen4_moe_prefill_g1_silu requires BF16 inputs")
    if w1.shape[1] != 160 or w1.shape[2] != x.shape[1]:
        raise ValueError(
            f"Unsupported w1 shape {tuple(w1.shape)} for x {tuple(x.shape)}"
        )
    if align_m not in (64, 128, 256) or sorted_ids.shape[0] < align_m:
        raise ValueError(
            f"sorted_ids len {sorted_ids.shape[0]} invalid for "
            f"align_m={align_m}"
        )

    num_tokens = x.shape[0]
    hidden_size = x.shape[1]
    num_valid_tokens = num_tokens * top_k
    # moe_align_block_size allocates max_padded = num_valid + E * (B - 1),
    # which may not be a multiple of B when num_valid % B != 0; since every
    # expert pads to a multiple of B, num_tokens_post_padded <= (len // B) * B.
    em = (sorted_ids.shape[0] // align_m) * align_m

    d1_act = torch.empty((em, 80), dtype=torch.bfloat16, device=x.device)
    inv_perm = torch.empty(
        (num_valid_tokens,), dtype=torch.int32, device=x.device
    )
    m_indices = torch.full((em,), -1, dtype=torch.int32, device=x.device)

    _build_inv_perm_and_m_indices_kernel[(em // align_m,)](
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        inv_perm,
        m_indices,
        num_valid_tokens,
        BLOCK_M=align_m,
        num_warps=4,
    )

    block_m = 128 if align_m >= 128 else 64
    num_warps = 8 if block_m == 128 else 4
    musa_opts = musa_lowering_options(
        x.device,
        fp32_vector_width=4,
        exp2_vector_width=4,
        exp2_native=True,
    )
    _qwen4_moe_prefill_g1_silu_80_kernel[(em // block_m,)](
        x,
        w1,
        d1_act,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        hidden_size,
        num_valid_tokens,
        x.stride(0),
        x.stride(1),
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        d1_act.stride(0),
        d1_act.stride(1),
        top_k=top_k,
        ALIGN_M=align_m,
        BLOCK_M=block_m,
        BLOCK_K=64,
        num_warps=num_warps,
        num_stages=1,
        **musa_opts,
    )
    return d1_act, inv_perm, m_indices


@triton.jit
def _qwen4_moe_count_experts_kernel(
    ids_ptr,
    counts_ptr,
    num_valid_tokens,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_valid_tokens
    exp_id = tl.load(ids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + exp_id, 1, mask=mask)


@triton.jit
def _qwen4_moe_count_scatter_kernel(
    ids_ptr,
    cursor_ptr,
    packed_tok_ptr,
    inv_perm_ptr,
    num_valid_tokens,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_valid_tokens
    exp_id = tl.load(ids_ptr + offs, mask=mask, other=0)
    pos = tl.atomic_add(cursor_ptr + exp_id, 1, mask=mask)
    tl.store(packed_tok_ptr + pos, offs.to(tl.int32), mask=mask)
    tl.store(inv_perm_ptr + offs, pos.to(tl.int32), mask=mask)


@triton.jit
def _qwen4_moe_build_tiles_kernel(
    counts_ptr,
    offsets_ptr,
    blk_offsets_ptr,
    blk_exp_ptr,
    blk_row_ptr,
    blk_len_ptr,
    BLOCK_M: tl.constexpr,
):
    exp_id = tl.program_id(0)
    cnt = tl.load(counts_ptr + exp_id)
    row0 = tl.load(offsets_ptr + exp_id)
    b0 = tl.load(blk_offsets_ptr + exp_id)
    num_blks = (cnt + BLOCK_M - 1) // BLOCK_M
    for b in range(0, num_blks):
        r = b * BLOCK_M
        rem = cnt - r
        ln = tl.minimum(rem, BLOCK_M)
        tl.store(blk_exp_ptr + b0 + b, exp_id)
        tl.store(blk_row_ptr + b0 + b, row0 + r)
        tl.store(blk_len_ptr + b0 + b, ln)


@triton.jit
def _qwen4_moe_prefill_g1_packed_silu_80_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    packed_tok_ptr,
    blk_exp_ptr,
    blk_row_ptr,
    blk_len_ptr,
    total_blks_ptr,
    K_dim,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    top_k: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-padding 64+16 column-split fused gate/up GEMM + SiLU for I=80."""
    pid_m = tl.program_id(0)
    if pid_m >= tl.load(total_blks_ptr):
        return
    off_exp = tl.load(blk_exp_ptr + pid_m).to(tl.int64)
    row_start = tl.load(blk_row_ptr + pid_m)
    row_len = tl.load(blk_len_ptr + pid_m)
    offs_m = tl.arange(0, BLOCK_M)
    token_mask = offs_m < row_len
    packed_idx = row_start + offs_m
    offs_token = tl.load(packed_tok_ptr + packed_idx, mask=token_mask, other=0)

    offs_n0 = tl.arange(0, 64)
    offs_n1 = 64 + tl.arange(0, 16)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = (
        a_ptr
        + (offs_token[:, None] // top_k) * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_base = b_ptr + off_exp * stride_be
    bg0_ptrs = (
        b_base + offs_n0[None, :] * stride_bn + offs_k[:, None] * stride_bk
    )
    bu0_ptrs = bg0_ptrs + 80 * stride_bn
    bg1_ptrs = (
        b_base + offs_n1[None, :] * stride_bn + offs_k[:, None] * stride_bk
    )
    bu1_ptrs = bg1_ptrs + 80 * stride_bn

    ag0 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    au0 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    ag1 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    au1 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

    for k in range(0, tl.cdiv(K_dim, BLOCK_K)):
        k_rem = K_dim - k * BLOCK_K
        km = offs_k < k_rem
        a = tl.load(a_ptrs, mask=token_mask[:, None] & km[None, :], other=0.0)
        bg0 = tl.load(bg0_ptrs, mask=km[:, None], other=0.0)
        bu0 = tl.load(bu0_ptrs, mask=km[:, None], other=0.0)
        bg1 = tl.load(bg1_ptrs, mask=km[:, None], other=0.0)
        bu1 = tl.load(bu1_ptrs, mask=km[:, None], other=0.0)
        ag0 = tl.dot(a, bg0, ag0)
        au0 = tl.dot(a, bu0, au0)
        ag1 = tl.dot(a, bg1, ag1)
        au1 = tl.dot(a, bu1, au1)
        a_ptrs += BLOCK_K * stride_ak
        bg0_ptrs += BLOCK_K * stride_bk
        bu0_ptrs += BLOCK_K * stride_bk
        bg1_ptrs += BLOCK_K * stride_bk
        bu1_ptrs += BLOCK_K * stride_bk

    g0 = ag0.to(tl.bfloat16).to(tl.float32)
    u0 = au0.to(tl.bfloat16).to(tl.float32)
    g1 = ag1.to(tl.bfloat16).to(tl.float32)
    u1 = au1.to(tl.bfloat16).to(tl.float32)
    c_base = c_ptr + packed_idx[:, None] * stride_cm
    tl.store(
        c_base + offs_n0[None, :] * stride_cn,
        (g0 * tl.sigmoid(g0) * u0).to(tl.bfloat16),
        mask=token_mask[:, None],
    )
    tl.store(
        c_base + offs_n1[None, :] * stride_cn,
        (g1 * tl.sigmoid(g1) * u1).to(tl.bfloat16),
        mask=token_mask[:, None],
    )


def qwen4_moe_prefill_g1_silu_packed(
    x: torch.Tensor,
    w1: torch.Tensor,
    topk_ids: torch.Tensor,
    block_m: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-padding expert-packed gate/up GEMM + SiLU for Qwen3.8 Prefill MoE.

    Eliminates per-expert ``align_m`` padding rows and returns
    ``(d1_act, inv_perm, expert_counts)`` where ``d1_act`` has exact packed
    shape ``(M * top_k, 80)`` in BF16 and ``expert_counts`` has shape ``(E,)``
    in int32 suitable for ragged grouped down-projection GEMM.
    """
    if x.ndim != 2 or w1.ndim != 3 or topk_ids.ndim != 2:
        raise ValueError(
            "qwen4_moe_prefill_g1_silu_packed expects 2D x, 3D w1, 2D topk_ids"
        )
    if x.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16:
        raise ValueError(
            "qwen4_moe_prefill_g1_silu_packed requires BF16 inputs"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "qwen4_moe_prefill_g1_silu_packed requires int32/int64 topk_ids, "
            f"got {topk_ids.dtype}"
        )
    if topk_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"topk_ids rows {topk_ids.shape[0]} != x rows {x.shape[0]}"
        )
    if w1.shape[1] != 160 or w1.shape[2] != x.shape[1]:
        raise ValueError(
            f"Unsupported w1 shape {tuple(w1.shape)} for x {tuple(x.shape)}"
        )
    if block_m not in (64, 128):
        raise ValueError(f"Unsupported block_m={block_m}; expected 64 or 128")

    num_experts = w1.shape[0]
    hidden_size = x.shape[1]
    top_k = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1)
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()
    num_valid_tokens = flat_ids.shape[0]

    counts = torch.zeros((num_experts,), dtype=torch.int32, device=x.device)
    if num_valid_tokens == 0:
        d1_act = torch.empty((0, 80), dtype=torch.bfloat16, device=x.device)
        inv_perm = torch.empty((0,), dtype=torch.int32, device=x.device)
        return d1_act, inv_perm, counts

    _qwen4_moe_count_experts_kernel[(triton.cdiv(num_valid_tokens, 256),)](
        flat_ids,
        counts,
        num_valid_tokens,
        BLOCK=256,
        num_warps=4,
    )
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32) - counts
    cursor = offsets.clone()
    packed_tok = torch.empty(
        (num_valid_tokens,), dtype=torch.int32, device=x.device
    )
    inv_perm = torch.empty(
        (num_valid_tokens,), dtype=torch.int32, device=x.device
    )
    _qwen4_moe_count_scatter_kernel[(triton.cdiv(num_valid_tokens, 256),)](
        flat_ids,
        cursor,
        packed_tok,
        inv_perm,
        num_valid_tokens,
        BLOCK=256,
        num_warps=4,
    )

    blks_per_e = (counts + (block_m - 1)) // block_m
    blk_psum = torch.cumsum(blks_per_e, dim=0, dtype=torch.int32)
    blk_offs = blk_psum - blks_per_e
    total_blks = blk_psum[num_experts - 1 : num_experts]
    max_blks = num_valid_tokens // block_m + num_experts
    blk_exp = torch.empty((max_blks,), dtype=torch.int32, device=x.device)
    blk_row = torch.empty((max_blks,), dtype=torch.int32, device=x.device)
    blk_len = torch.empty((max_blks,), dtype=torch.int32, device=x.device)
    _qwen4_moe_build_tiles_kernel[(num_experts,)](
        counts,
        offsets,
        blk_offs,
        blk_exp,
        blk_row,
        blk_len,
        BLOCK_M=block_m,
        num_warps=1,
    )

    d1_act = torch.empty(
        (num_valid_tokens, 80), dtype=torch.bfloat16, device=x.device
    )
    musa_opts = musa_lowering_options(
        x.device,
        fp32_vector_width=4,
        exp2_vector_width=4,
        exp2_native=True,
    )
    _qwen4_moe_prefill_g1_packed_silu_80_kernel[(max_blks,)](
        x,
        w1,
        d1_act,
        packed_tok,
        blk_exp,
        blk_row,
        blk_len,
        total_blks,
        hidden_size,
        x.stride(0),
        x.stride(1),
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        d1_act.stride(0),
        d1_act.stride(1),
        top_k=top_k,
        BLOCK_M=block_m,
        BLOCK_K=64,
        num_warps=4 if block_m == 64 else 8,
        num_stages=1,
        **musa_opts,
    )
    return d1_act, inv_perm, counts


__all__ = ["qwen4_moe_prefill_g1_silu", "qwen4_moe_prefill_g1_silu_packed"]

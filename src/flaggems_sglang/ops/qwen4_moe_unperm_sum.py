# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Fused unpermute + router-weighted sum for expert-sorted MoE outputs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)


@triton.jit
def _qwen4_moe_unperm_sum_kernel(
    sorted_y_ptr,
    inv_perm_ptr,
    topk_w_ptr,
    out_ptr,
    stride_ym,
    stride_om,
    H_dim,
    K_top: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h < H_dim
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(0, K_top):
        src_row = tl.load(inv_perm_ptr + m * K_top + k).to(tl.int64)
        wt = tl.load(topk_w_ptr + m * K_top + k).to(tl.float32)
        val = tl.load(
            sorted_y_ptr + src_row * stride_ym + h, mask=mask, other=0.0
        ).to(tl.float32)
        acc += val * wt
    tl.store(
        out_ptr + m * stride_om + h,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def qwen4_moe_unperm_sum(
    sorted_y: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather expert-sorted outputs back into token order with weighted sum."""
    if sorted_y.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError(
            "qwen4_moe_unperm_sum expects 2D sorted_y and 2D topk_weights"
        )
    if sorted_y.stride(1) != 1:
        raise ValueError("qwen4_moe_unperm_sum requires contiguous hidden dim")
    num_tokens, top_k = topk_weights.shape
    hidden_size = sorted_y.shape[1]
    if inv_perm.shape != (num_tokens * top_k,) or not inv_perm.is_contiguous():
        raise ValueError("inv_perm must be contiguous (M * top_k,)")
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    if out is None:
        out = torch.empty(
            (num_tokens, hidden_size),
            dtype=sorted_y.dtype,
            device=sorted_y.device,
        )
    elif out.shape != (num_tokens, hidden_size) or out.stride(1) != 1:
        raise ValueError("out has invalid shape or stride")
    if num_tokens == 0:
        return out

    block_h = 512 if hidden_size >= 512 else 256
    musa_opts = musa_lowering_options(sorted_y.device, fp32_vector_width=4)
    _qwen4_moe_unperm_sum_kernel[
        (num_tokens, triton.cdiv(hidden_size, block_h))
    ](
        sorted_y,
        inv_perm,
        topk_weights,
        out,
        sorted_y.stride(0),
        out.stride(0),
        hidden_size,
        K_top=top_k,
        BLOCK_H=block_h,
        num_warps=2,
        **musa_opts,
    )
    return out


__all__ = ["qwen4_moe_unperm_sum"]

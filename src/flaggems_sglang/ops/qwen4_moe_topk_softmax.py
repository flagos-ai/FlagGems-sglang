# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Fused softmax routing for Qwen4 MoE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)

__all__ = ["qwen4_moe_topk_softmax"]


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_logits_row",
        "stride_w_row",
        "stride_ids_row",
    ]
)
def _qwen4_moe_topk_softmax_bf16_packed_kernel(
    logits_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    num_tokens,
    num_experts,
    stride_logits_row,
    stride_w_row,
    stride_ids_row,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact BF16 top-K + renormalized softmax via packed uint32 tl.max."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    e_mask = offs < num_experts
    x_bf16 = tl.load(
        logits_ptr + row * stride_logits_row + offs,
        mask=e_mask,
        other=-float("inf"),
    ).to(tl.bfloat16)
    x_f32 = x_bf16.to(tl.float32)
    is_nan = x_f32 != x_f32
    # Canonicalize -0.0 -> +0.0 so ties break toward the lower expert ID.
    x_f32 = tl.where(x_f32 == 0.0, 0.0, x_f32)
    x_f32 = tl.where(
        e_mask, tl.where(is_nan, float("inf"), x_f32), -float("inf")
    )
    bits = (x_f32.to(tl.uint32, bitcast=True) >> 16) & 0xFFFF
    sign_neg = (bits & 0x8000) != 0
    u16 = tl.where(sign_neg, (~bits) & 0xFFFF, bits ^ 0x8000)
    keys = (u16 << 10) | ((1023 - offs).to(tl.uint32))
    keys = tl.where(e_mask, keys, tl.full((BLOCK_E,), 0, dtype=tl.uint32))

    k_offs = tl.arange(0, BLOCK_K)
    v_vec = tl.full((BLOCK_K,), -float("inf"), dtype=tl.float32)
    i_vec = tl.zeros((BLOCK_K,), dtype=tl.int32)
    for k_i in tl.static_range(0, TOPK):
        best_key = tl.max(keys, axis=0)
        best_idx = (1023 - (best_key & 0x3FF)).to(tl.int32)
        best_u16 = (best_key >> 10) & 0xFFFF
        pos = (best_u16 & 0x8000) != 0
        raw16 = tl.where(pos, best_u16 ^ 0x8000, (~best_u16) & 0xFFFF)
        best_val = (raw16 << 16).to(tl.float32, bitcast=True)
        keys = tl.where(
            offs == best_idx, tl.full((BLOCK_E,), 0, dtype=tl.uint32), keys
        )
        v_vec = tl.where(k_offs == k_i, best_val, v_vec)
        i_vec = tl.where(k_offs == k_i, best_idx, i_vec)

    vmax = tl.max(v_vec, axis=0)
    exps = tl.where(k_offs < TOPK, tl.exp(v_vec - vmax), 0.0)
    w_vec = exps / tl.maximum(tl.sum(exps, axis=0), 1e-20)
    k_mask = (row < num_tokens) & (k_offs < TOPK)
    tl.store(
        topk_weights_ptr + row * stride_w_row + k_offs, w_vec, mask=k_mask
    )
    tl.store(topk_ids_ptr + row * stride_ids_row + k_offs, i_vec, mask=k_mask)


@triton.jit
def _argmax_with_index(left_score, left_idx, right_score, right_idx):
    take_left = (left_score > right_score) | (
        (left_score == right_score) & (left_idx < right_idx)
    )
    return (
        tl.where(take_left, left_score, right_score),
        tl.where(take_left, left_idx, right_idx),
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_logits_row",
        "stride_w_row",
        "stride_ids_row",
    ]
)
def _qwen4_moe_topk_softmax_kernel(
    logits_ptr,
    bias_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    num_tokens,
    num_experts,
    stride_logits_row,
    stride_logits_col,
    stride_bias,
    stride_w_row,
    stride_w_col,
    stride_ids_row,
    stride_ids_col,
    softcap,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    e_mask = offs < num_experts
    logits = tl.load(
        logits_ptr + row * stride_logits_row + offs * stride_logits_col,
        mask=e_mask,
        other=-float("inf"),
    ).to(tl.float32)
    if HAS_SOFTCAP:
        scaled = logits / softcap
        logits = tl.where(
            e_mask,
            softcap * (2.0 * tl.sigmoid(2.0 * scaled) - 1.0),
            -float("inf"),
        )

    if RENORMALIZE and not HAS_BIAS:
        # Softmax is strictly monotonic: select top-K directly on logits and
        # apply softmax over only the K selected entries (avoids full-E exp/sum
        # and eliminates the second per-iteration tl.sum reduction).
        sel_scores = tl.where(logits == logits, logits, float("inf"))
        sel_indices = tl.where(e_mask, offs, BLOCK_E)
        sel_scores = tl.where(e_mask, sel_scores, -float("inf"))

        k_offs = tl.arange(0, BLOCK_K)
        v_vec = tl.full((BLOCK_K,), -float("inf"), dtype=tl.float32)
        i_vec = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k_i in tl.static_range(0, TOPK):
            val, idx = tl.reduce(
                (sel_scores, sel_indices), 0, _argmax_with_index
            )
            selected = offs == idx
            sel_scores = tl.where(selected, -float("inf"), sel_scores)
            sel_indices = tl.where(selected, BLOCK_E, sel_indices)
            v_vec = tl.where(k_offs == k_i, val, v_vec)
            i_vec = tl.where(k_offs == k_i, idx, i_vec)

        vmax = tl.max(v_vec, axis=0)
        exps = tl.where(k_offs < TOPK, tl.exp(v_vec - vmax), 0.0)
        w_vec = exps / tl.maximum(tl.sum(exps, axis=0), 1e-20)
    else:
        row_max = tl.max(logits, axis=0)
        exp_vals = tl.where(e_mask, tl.exp(logits - row_max), 0.0)
        probs = exp_vals / tl.sum(exp_vals, axis=0)

        sel_scores = probs
        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + offs * stride_bias, mask=e_mask, other=0.0
            )
            sel_scores += bias.to(tl.float32)
        sel_scores = tl.where(
            sel_scores == sel_scores, sel_scores, float("inf")
        )
        # Sentinel indices keep removed/padded lanes behind valid -inf scores.
        sel_indices = tl.where(e_mask, offs, BLOCK_E)
        sel_scores = tl.where(e_mask, sel_scores, -float("inf"))

        k_offs = tl.arange(0, BLOCK_K)
        w_vec = tl.zeros((BLOCK_K,), dtype=tl.float32)
        i_vec = tl.zeros((BLOCK_K,), dtype=tl.int32)
        w_sum = tl.full((), 0.0, dtype=tl.float32)
        for k_i in tl.static_range(0, TOPK):
            _, idx = tl.reduce(
                (sel_scores, sel_indices), 0, _argmax_with_index
            )
            selected = offs == idx
            val = tl.sum(tl.where(selected, probs, 0.0), axis=0)
            sel_scores = tl.where(selected, -float("inf"), sel_scores)
            sel_indices = tl.where(selected, BLOCK_E, sel_indices)
            w_sum += val
            w_vec = tl.where(k_offs == k_i, val, w_vec)
            i_vec = tl.where(k_offs == k_i, idx, i_vec)

        if RENORMALIZE:
            w_vec = w_vec / tl.maximum(w_sum, 1e-20)
    tl.store(
        topk_weights_ptr + row * stride_w_row + k_offs * stride_w_col,
        w_vec,
        mask=(row < num_tokens) & (k_offs < TOPK),
    )
    tl.store(
        topk_ids_ptr + row * stride_ids_row + k_offs * stride_ids_col,
        i_vec,
        mask=(row < num_tokens) & (k_offs < TOPK),
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_logits_row",
        "stride_w_row",
        "stride_ids_row",
    ]
)
def _qwen4_moe_topk_softmax_2d_kernel(
    logits_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    num_tokens,
    num_experts,
    stride_logits_row,
    stride_logits_col,
    stride_w_row,
    stride_w_col,
    stride_ids_row,
    stride_ids_col,
    softcap,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = tl.arange(0, BLOCK_E)
    r_mask = rows < num_tokens
    e_mask = offs < num_experts
    mask = r_mask[:, None] & e_mask[None, :]
    logits = tl.load(
        logits_ptr
        + rows[:, None] * stride_logits_row
        + offs[None, :] * stride_logits_col,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    if HAS_SOFTCAP:
        scaled = logits / softcap
        logits = tl.where(
            mask,
            softcap * (2.0 * tl.sigmoid(2.0 * scaled) - 1.0),
            -float("inf"),
        )
    sel_scores = tl.where(logits == logits, logits, float("inf"))
    sel_scores = tl.where(mask, sel_scores, -float("inf"))
    sel_indices = tl.broadcast_to(
        tl.where(e_mask, offs, BLOCK_E)[None, :], (BLOCK_M, BLOCK_E)
    )

    k_offs = tl.arange(0, BLOCK_K)
    v_vec = tl.full((BLOCK_M, BLOCK_K), -float("inf"), dtype=tl.float32)
    i_vec = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int32)
    for k_i in tl.static_range(0, TOPK):
        val, idx = tl.reduce((sel_scores, sel_indices), 1, _argmax_with_index)
        selected = offs[None, :] == idx[:, None]
        sel_scores = tl.where(selected, -float("inf"), sel_scores)
        sel_indices = tl.where(selected, BLOCK_E, sel_indices)
        v_vec = tl.where(k_offs[None, :] == k_i, val[:, None], v_vec)
        i_vec = tl.where(k_offs[None, :] == k_i, idx[:, None], i_vec)

    vmax = tl.max(v_vec, axis=1)[:, None]
    exps = tl.where(k_offs[None, :] < TOPK, tl.exp(v_vec - vmax), 0.0)
    w_vec = exps / tl.maximum(tl.sum(exps, axis=1)[:, None], 1e-20)
    k_mask = r_mask[:, None] & (k_offs[None, :] < TOPK)
    tl.store(
        topk_weights_ptr
        + rows[:, None] * stride_w_row
        + k_offs[None, :] * stride_w_col,
        w_vec,
        mask=k_mask,
    )
    tl.store(
        topk_ids_ptr
        + rows[:, None] * stride_ids_row
        + k_offs[None, :] * stride_ids_col,
        i_vec,
        mask=k_mask,
    )


def qwen4_moe_topk_softmax(
    router_logits: torch.Tensor,
    topk: int,
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    moe_softcapping: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 routing weights and int32 expert IDs in score order.

    Correction bias affects expert selection only. Tied scores prefer the
    lower expert ID. Caller-provided outputs must have non-overlapping elements
    and must use storage distinct from the inputs and each other.
    """
    device = router_logits.device
    float_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        router_logits.ndim != 2
        or router_logits.dtype not in float_dtypes
        or device.type in ("cpu", "meta")
    ):
        raise ValueError("router_logits must be a 2-D accelerator tensor")
    num_tokens, num_experts = router_logits.shape
    if num_experts > 1024:
        raise ValueError("router_logits supports at most 1024 experts")
    if not 1 <= topk <= min(32, num_experts):
        raise ValueError("topk must be between 1 and min(32, num_experts)")
    if correction_bias is not None and (
        correction_bias.shape != (num_experts,)
        or correction_bias.device != device
        or not correction_bias.is_floating_point()
    ):
        raise ValueError(
            "correction_bias must be a float vector on the logits device"
        )

    shape = (num_tokens, topk)
    if topk_weights is None:
        topk_weights = torch.empty(shape, dtype=torch.float32, device=device)
    elif (
        topk_weights.shape != shape
        or topk_weights.device != device
        or topk_weights.dtype != torch.float32
    ):
        raise ValueError("topk_weights must match the output shape and dtype")
    if topk_ids is None:
        topk_ids = torch.empty(shape, dtype=torch.int32, device=device)
    elif (
        topk_ids.shape != shape
        or topk_ids.device != device
        or topk_ids.dtype != torch.int32
    ):
        raise ValueError("topk_ids must match the output shape and be int32")
    if num_tokens == 0:
        return topk_weights, topk_ids

    softcap = float(moe_softcapping)
    block_e = max(16, triton.next_power_of_2(num_experts))
    block_k = triton.next_power_of_2(topk)
    if (
        router_logits.dtype == torch.bfloat16
        and renormalize
        and correction_bias is None
        and softcap == 0.0
        and num_experts <= 1024
        and router_logits.stride(1) == 1
        and topk_weights.stride(1) == 1
        and topk_ids.stride(1) == 1
    ):
        extra = musa_lowering_options(device, local_max_vector_width=4)
        _qwen4_moe_topk_softmax_bf16_packed_kernel[(num_tokens,)](
            router_logits,
            topk_weights,
            topk_ids,
            num_tokens,
            num_experts,
            router_logits.stride(0),
            topk_weights.stride(0),
            topk_ids.stride(0),
            BLOCK_E=block_e,
            TOPK=topk,
            BLOCK_K=block_k,
            num_warps=2,
            num_stages=1,
            **extra,
        )
        return topk_weights, topk_ids
    if (
        renormalize
        and correction_bias is None
        and num_tokens >= 64
        and block_e >= 256
    ):
        block_m = 4
        _qwen4_moe_topk_softmax_2d_kernel[(triton.cdiv(num_tokens, block_m),)](
            router_logits,
            topk_weights,
            topk_ids,
            num_tokens,
            num_experts,
            *router_logits.stride(),
            *topk_weights.stride(),
            *topk_ids.stride(),
            softcap,
            BLOCK_M=block_m,
            BLOCK_E=block_e,
            TOPK=topk,
            BLOCK_K=block_k,
            HAS_SOFTCAP=softcap > 0.0,
            num_warps=8,
            num_stages=1,
        )
        return topk_weights, topk_ids
    _qwen4_moe_topk_softmax_kernel[(num_tokens,)](
        router_logits,
        correction_bias if correction_bias is not None else router_logits,
        topk_weights,
        topk_ids,
        num_tokens,
        num_experts,
        *router_logits.stride(),
        correction_bias.stride(0) if correction_bias is not None else 0,
        *topk_weights.stride(),
        *topk_ids.stride(),
        softcap,
        BLOCK_E=block_e,
        TOPK=topk,
        BLOCK_K=block_k,
        HAS_BIAS=correction_bias is not None,
        HAS_SOFTCAP=softcap > 0.0,
        RENORMALIZE=bool(renormalize),
        num_warps=2,
        num_stages=1,
    )
    return topk_weights, topk_ids

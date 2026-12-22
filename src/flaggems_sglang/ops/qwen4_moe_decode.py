# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Fused MUSA-Graph-safe Decode MoE kernels for Qwen3.8 (I=80, H=2560).

``qwen4_moe_decode_g1_silu`` fuses the gate/up projection and SiLU activation
using native 16x64 SQMMA tiles (``BLOCK_N=64, BLOCK_K=128``), eliminating the
intermediate ``[M, top_k, 160]`` buffer and separate ``silu_and_mul`` launch.

``qwen4_moe_decode_g2`` unrolls the exact ``K = 64 + 16`` reduction with
persistent N-tile loops (``TILES_N``) so each CTA loads the ``16x80``
activation block once and streams ``w2`` at ~95% of MTT S5000 HBM bandwidth.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)


@triton.jit
def _qwen4_moe_decode_g1_silu_80_kernel(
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused gate/up GEMM + SiLU for I=80 using 16x64 SQMMA tiles."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_tok = tl.load(sorted_ids_ptr + offs_m)
    tm = offs_tok < num_valid_tokens
    exp = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = offs_n < 80
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = (
        a_ptr
        + (offs_tok[:, None] // top_k) * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_base = b_ptr + exp * stride_be
    bg_ptrs = (
        b_base + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk
    )
    bu_ptrs = bg_ptrs + 80 * stride_bn

    ag = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    au = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K_dim, BLOCK_K)):
        k_rem = K_dim - k * BLOCK_K
        km = offs_k < k_rem
        a = tl.load(a_ptrs, mask=tm[:, None] & km[None, :], other=0.0)
        bg = tl.load(bg_ptrs, mask=nm[:, None] & km[None, :], other=0.0)
        bu = tl.load(bu_ptrs, mask=nm[:, None] & km[None, :], other=0.0)
        ag = tl.dot(a, tl.trans(bg), ag)
        au = tl.dot(a, tl.trans(bu), au)
        a_ptrs += BLOCK_K * stride_ak
        bg_ptrs += BLOCK_K * stride_bk
        bu_ptrs += BLOCK_K * stride_bk

    g = ag.to(tl.bfloat16).to(tl.float32)
    u = au.to(tl.bfloat16).to(tl.float32)
    c_ptrs = (
        c_ptr + offs_tok[:, None] * stride_cm + offs_n[None, :] * stride_cn
    )
    tl.store(
        c_ptrs,
        (g * tl.sigmoid(g) * u).to(tl.bfloat16),
        mask=tm[:, None] & nm[None, :],
    )


@triton.jit
def _qwen4_moe_decode_g2_80_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N_dim,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_N: tl.constexpr,
):
    """Unrolled K=64+16 down-projection GEMM with persistent N-tile loops."""
    pid_m = tl.program_id(0)
    pid_ng = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_tok = tl.load(sorted_ids_ptr + offs_m)
    tm = offs_tok < num_valid_tokens
    exp = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    w = tl.load(topk_weights_ptr + offs_tok, mask=tm, other=0.0).to(tl.float32)

    k0 = tl.arange(0, 64)
    k1 = 64 + tl.arange(0, 16)
    a0 = tl.load(
        a_ptr + offs_tok[:, None] * stride_am + k0[None, :] * stride_ak,
        mask=tm[:, None],
        other=0.0,
    )
    a1 = tl.load(
        a_ptr + offs_tok[:, None] * stride_am + k1[None, :] * stride_ak,
        mask=tm[:, None],
        other=0.0,
    )

    b_base = b_ptr + exp * stride_be
    c_base = c_ptr + offs_tok[:, None] * stride_cm
    n_start = pid_ng * (TILES_N * BLOCK_N)
    for t in range(0, TILES_N):
        offs_n = n_start + t * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = offs_n < N_dim
        b0 = tl.load(
            b_base + offs_n[:, None] * stride_bn + k0[None, :] * stride_bk,
            mask=nm[:, None],
            other=0.0,
        )
        b1 = tl.load(
            b_base + offs_n[:, None] * stride_bn + k1[None, :] * stride_bk,
            mask=nm[:, None],
            other=0.0,
        )
        acc = tl.dot(a0, tl.trans(b0))
        acc = tl.dot(a1, tl.trans(b1), acc)
        acc = acc * w[:, None]
        tl.store(
            c_base + offs_n[None, :] * stride_cn,
            acc.to(tl.bfloat16),
            mask=tm[:, None] & nm[None, :],
        )


def qwen4_moe_decode_g1_silu(
    x: torch.Tensor,
    w1: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run fused Decode MoE gate/up GEMM + SiLU for I=80 (BLOCK_M=16)."""
    if x.ndim != 2 or w1.ndim != 3:
        raise ValueError("qwen4_moe_decode_g1_silu expects 2D x and 3D w1")
    if x.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16:
        raise ValueError("qwen4_moe_decode_g1_silu requires BF16 inputs")
    if w1.shape[1] != 160 or w1.shape[2] != x.shape[1]:
        raise ValueError(
            f"Unsupported w1 shape {tuple(w1.shape)} for x {tuple(x.shape)}"
        )

    num_tokens, hidden_size = x.shape
    num_valid = num_tokens * top_k
    if out is None:
        out = torch.empty(
            (num_valid, 80), dtype=torch.bfloat16, device=x.device
        )
    else:
        if out.shape != (num_valid, 80) or out.dtype != torch.bfloat16:
            raise ValueError(
                f"out must have shape {(num_valid, 80)} and dtype bfloat16"
            )
    if num_valid == 0:
        return out

    num_m_blks = sorted_ids.shape[0] // 16
    musa_opts = musa_lowering_options(
        x.device,
        fp32_vector_width=4,
        exp2_vector_width=4,
        exp2_native=True,
    )
    _qwen4_moe_decode_g1_silu_80_kernel[(num_m_blks, 2)](
        x,
        w1,
        out,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        hidden_size,
        num_valid,
        x.stride(0),
        x.stride(1),
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        out.stride(0),
        out.stride(1),
        top_k=top_k,
        BLOCK_M=16,
        BLOCK_N=64,
        BLOCK_K=128,
        num_warps=4,
        num_stages=1,
        **musa_opts,
    )
    return out


def qwen4_moe_decode_g2(
    c1_act: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run unrolled K=64+16 Decode MoE down-projection GEMM (BLOCK_M=16)."""
    if c1_act.ndim != 2 or w2.ndim != 3:
        raise ValueError("qwen4_moe_decode_g2 expects 2D c1_act and 3D w2")
    if c1_act.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("qwen4_moe_decode_g2 requires BF16 inputs")
    if c1_act.shape[1] != 80 or w2.shape[2] != 80:
        raise ValueError(
            f"Unsupported shapes c1_act={tuple(c1_act.shape)}, "
            f"w2={tuple(w2.shape)}"
        )

    num_valid = c1_act.shape[0]
    hidden_size = w2.shape[1]
    if out is None:
        out = torch.empty(
            (num_valid, hidden_size),
            dtype=torch.bfloat16,
            device=c1_act.device,
        )
    else:
        if (
            out.shape != (num_valid, hidden_size)
            or out.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"out must have shape {(num_valid, hidden_size)} and BF16"
            )
    if num_valid == 0:
        return out

    tw_flat = topk_weights.reshape(-1)
    if not tw_flat.is_contiguous():
        tw_flat = tw_flat.contiguous()

    num_m_blks = sorted_ids.shape[0] // 16
    if num_valid >= 1280 and hidden_size % 128 == 0:
        tiles_n = 2
    elif num_valid < 320 and hidden_size % 640 == 0:
        tiles_n = 10
    elif hidden_size % 256 == 0:
        tiles_n = 4
    else:
        tiles_n = 1
    grid_n = triton.cdiv(hidden_size, 64 * tiles_n)
    musa_opts = musa_lowering_options(c1_act.device, fp32_vector_width=4)
    _qwen4_moe_decode_g2_80_kernel[(num_m_blks, grid_n)](
        c1_act,
        w2,
        out,
        tw_flat,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        hidden_size,
        num_valid,
        c1_act.stride(0),
        c1_act.stride(1),
        w2.stride(0),
        w2.stride(1),
        w2.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_M=16,
        BLOCK_N=64,
        TILES_N=tiles_n,
        num_warps=4,
        num_stages=1,
        **musa_opts,
    )
    return out


__all__ = ["qwen4_moe_decode_g1_silu", "qwen4_moe_decode_g2"]

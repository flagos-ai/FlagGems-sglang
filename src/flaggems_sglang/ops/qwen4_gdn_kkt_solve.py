# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Fused GQA-reused BT=64 KKT inverse for chunked GDN prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)

__all__ = ["qwen4_gdn_kkt_solve"]


@triton.jit(do_not_specialize=["T"])
def _qwen4_gdn_kkt_build_gqa_kernel(
    k_ptr,
    g_ptr,
    beta_ptr,
    L_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    """Build strictly lower-triangular L = tril(beta * exp(g_i - g_j) * K K^T).

    Computes a single 64x64 K-Gram matrix per key head via SQMMA and reuses it
    across all G = H // Hg value heads sharing that key head.
    """
    i_t = tl.program_id(0).to(tl.int64)
    i_hg = tl.program_id(1).to(tl.int64)
    G: tl.constexpr = H // Hg
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_c = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    seq_len = eos - bos
    t0 = i_c * BT
    if t0 >= seq_len:
        return

    o64 = tl.arange(0, 64)
    ok = tl.arange(0, K)
    m64 = (t0 + o64) < seq_len
    kb = k_ptr + (bos * Hg + i_hg) * K
    k64 = tl.load(
        kb + (t0 + o64)[:, None] * (Hg * K) + ok[None, :],
        mask=m64[:, None],
        other=0.0,
    )
    G64 = tl.dot(k64, tl.trans(k64))
    tril_m = o64[:, None] > o64[None, :]
    LOG2E: tl.constexpr = 1.4426950408889634

    for r in range(0, G):
        i_h = i_hg * G + r
        gb = g_ptr + bos * H + i_h
        bb = beta_ptr + bos * H + i_h
        g64 = (
            tl.load(gb + (t0 + o64) * H, mask=m64, other=0.0).to(tl.float32)
            * LOG2E
        )
        b64 = tl.load(bb + (t0 + o64) * H, mask=m64, other=0.0).to(tl.float32)
        d64 = g64[:, None] - g64[None, :]
        L64 = (
            tl.where(
                tril_m & m64[:, None] & m64[None, :] & (d64 <= 0.0),
                G64 * tl.math.exp2(tl.where(d64 <= 0.0, d64, 0.0)),
                0.0,
            )
            * b64[:, None]
        )
        Lb = L_ptr + (bos * H + i_h) * BT
        tl.store(
            Lb + (t0 + o64)[:, None] * (H * BT) + o64[None, :],
            L64,
            mask=m64[:, None],
        )


@triton.jit(do_not_specialize=["T"])
def _qwen4_gdn_solve_tril_16x16_kernel(
    L_ptr,
    Ai16_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    """Exact forward substitution on each 16x16 diagonal sub-block."""
    pid = tl.program_id(0).to(tl.int64)
    i_t = pid // 4
    i_sub = pid % 4
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_c = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    seq_len = eos - bos
    t_sub = i_c * BT + i_sub * 16
    if t_sub >= seq_len:
        return

    o16 = tl.arange(0, 16)
    m16 = (t_sub + o16) < seq_len
    Lb = L_ptr + (bos * H + i_h) * BT
    L = tl.load(
        Lb + (t_sub + o16)[:, None] * (H * BT) + (i_sub * 16 + o16)[None, :],
        mask=m16[:, None],
        other=0.0,
    )
    Ai = -L
    for i in range(2, 16):
        row_m = (o16 == i)[:, None]
        lt_m = (o16 < i)[:, None]
        r = tl.sum(tl.where(row_m, L, 0.0), axis=0)
        u = tl.sum(tl.where(lt_m, r[:, None] * Ai, 0.0), axis=0)
        Ai = tl.where(row_m, Ai - u[None, :], Ai)
    eye = (o16[:, None] == o16[None, :]).to(tl.float32)
    Ai = Ai + eye
    Ab = Ai16_ptr + (bos * H + i_h) * 16
    tl.store(
        Ab + (t_sub + o16)[:, None] * (H * 16) + o16[None, :],
        Ai,
        mask=m16[:, None],
    )


@triton.jit(do_not_specialize=["T"])
def _qwen4_gdn_merge_16x16_to_64x64_kernel(
    L_ptr,
    Ai16_ptr,
    A_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    PREC: tl.constexpr,
):
    """Merge four 16x16 exact diagonal inverses into the full 64x64 inverse."""
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_c = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    seq_len = eos - bos
    t0 = i_c * BT
    if t0 >= seq_len:
        return

    o16 = tl.arange(0, 16)
    t1, t2, t3 = t0 + 16, t0 + 32, t0 + 48
    m0 = (t0 + o16) < seq_len
    m1 = (t1 + o16) < seq_len
    m2 = (t2 + o16) < seq_len
    m3 = (t3 + o16) < seq_len
    Lb = L_ptr + (bos * H + i_h) * BT
    Ib = Ai16_ptr + (bos * H + i_h) * 16
    Ab = A_ptr + (bos * H + i_h) * BT
    a_ty = A_ptr.dtype.element_ty
    z16 = tl.zeros((16, 16), dtype=a_ty)

    Ai00 = tl.load(
        Ib + (t0 + o16)[:, None] * (H * 16) + o16[None, :],
        mask=m0[:, None],
        other=0.0,
    )
    Ai11 = tl.load(
        Ib + (t1 + o16)[:, None] * (H * 16) + o16[None, :],
        mask=m1[:, None],
        other=0.0,
    )
    Ai22 = tl.load(
        Ib + (t2 + o16)[:, None] * (H * 16) + o16[None, :],
        mask=m2[:, None],
        other=0.0,
    )
    Ai33 = tl.load(
        Ib + (t3 + o16)[:, None] * (H * 16) + o16[None, :],
        mask=m3[:, None],
        other=0.0,
    )

    L10 = tl.load(
        Lb + (t1 + o16)[:, None] * (H * BT) + o16[None, :],
        mask=m1[:, None],
        other=0.0,
    )
    L21 = tl.load(
        Lb + (t2 + o16)[:, None] * (H * BT) + (16 + o16)[None, :],
        mask=m2[:, None],
        other=0.0,
    )
    L32 = tl.load(
        Lb + (t3 + o16)[:, None] * (H * BT) + (32 + o16)[None, :],
        mask=m3[:, None],
        other=0.0,
    )
    L20 = tl.load(
        Lb + (t2 + o16)[:, None] * (H * BT) + o16[None, :],
        mask=m2[:, None],
        other=0.0,
    )
    L31 = tl.load(
        Lb + (t3 + o16)[:, None] * (H * BT) + (16 + o16)[None, :],
        mask=m3[:, None],
        other=0.0,
    )
    L30 = tl.load(
        Lb + (t3 + o16)[:, None] * (H * BT) + o16[None, :],
        mask=m3[:, None],
        other=0.0,
    )

    Ai10 = -tl.dot(
        tl.dot(Ai11, L10, input_precision=PREC), Ai00, input_precision=PREC
    )
    Ai21 = -tl.dot(
        tl.dot(Ai22, L21, input_precision=PREC), Ai11, input_precision=PREC
    )
    Ai32 = -tl.dot(
        tl.dot(Ai33, L32, input_precision=PREC), Ai22, input_precision=PREC
    )
    Ai20 = -tl.dot(
        Ai22,
        tl.dot(L20, Ai00, input_precision=PREC)
        + tl.dot(L21, Ai10, input_precision=PREC),
        input_precision=PREC,
    )
    Ai31 = -tl.dot(
        Ai33,
        tl.dot(L31, Ai11, input_precision=PREC)
        + tl.dot(L32, Ai21, input_precision=PREC),
        input_precision=PREC,
    )
    Ai30 = -tl.dot(
        Ai33,
        tl.dot(L30, Ai00, input_precision=PREC)
        + tl.dot(L31, Ai10, input_precision=PREC)
        + tl.dot(L32, Ai20, input_precision=PREC),
        input_precision=PREC,
    )

    tl.store(
        Ab + (t0 + o16)[:, None] * (H * BT) + o16[None, :],
        Ai00.to(a_ty),
        mask=m0[:, None],
    )
    tl.store(
        Ab + (t0 + o16)[:, None] * (H * BT) + (16 + o16)[None, :],
        z16,
        mask=m0[:, None],
    )
    tl.store(
        Ab + (t0 + o16)[:, None] * (H * BT) + (32 + o16)[None, :],
        z16,
        mask=m0[:, None],
    )
    tl.store(
        Ab + (t0 + o16)[:, None] * (H * BT) + (48 + o16)[None, :],
        z16,
        mask=m0[:, None],
    )
    tl.store(
        Ab + (t1 + o16)[:, None] * (H * BT) + o16[None, :],
        Ai10.to(a_ty),
        mask=m1[:, None],
    )
    tl.store(
        Ab + (t1 + o16)[:, None] * (H * BT) + (16 + o16)[None, :],
        Ai11.to(a_ty),
        mask=m1[:, None],
    )
    tl.store(
        Ab + (t1 + o16)[:, None] * (H * BT) + (32 + o16)[None, :],
        z16,
        mask=m1[:, None],
    )
    tl.store(
        Ab + (t1 + o16)[:, None] * (H * BT) + (48 + o16)[None, :],
        z16,
        mask=m1[:, None],
    )
    tl.store(
        Ab + (t2 + o16)[:, None] * (H * BT) + o16[None, :],
        Ai20.to(a_ty),
        mask=m2[:, None],
    )
    tl.store(
        Ab + (t2 + o16)[:, None] * (H * BT) + (16 + o16)[None, :],
        Ai21.to(a_ty),
        mask=m2[:, None],
    )
    tl.store(
        Ab + (t2 + o16)[:, None] * (H * BT) + (32 + o16)[None, :],
        Ai22.to(a_ty),
        mask=m2[:, None],
    )
    tl.store(
        Ab + (t2 + o16)[:, None] * (H * BT) + (48 + o16)[None, :],
        z16,
        mask=m2[:, None],
    )
    tl.store(
        Ab + (t3 + o16)[:, None] * (H * BT) + o16[None, :],
        Ai30.to(a_ty),
        mask=m3[:, None],
    )
    tl.store(
        Ab + (t3 + o16)[:, None] * (H * BT) + (16 + o16)[None, :],
        Ai31.to(a_ty),
        mask=m3[:, None],
    )
    tl.store(
        Ab + (t3 + o16)[:, None] * (H * BT) + (32 + o16)[None, :],
        Ai32.to(a_ty),
        mask=m3[:, None],
    )
    tl.store(
        Ab + (t3 + o16)[:, None] * (H * BT) + (48 + o16)[None, :],
        Ai33.to(a_ty),
        mask=m3[:, None],
    )


def qwen4_gdn_kkt_solve(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    T: int,
    H: int,
    Hg: int,
    K: int,
    BT: int = 64,
    input_precision: str = "tf32",
) -> torch.Tensor:
    """Compute fused GQA-reused BT=64 KKT inverse into caller-owned ``A``."""
    if BT != 64:
        raise ValueError(f"qwen4_gdn_kkt_solve requires BT=64, got {BT}")
    if H <= 0 or Hg <= 0 or H % Hg != 0:
        raise ValueError(f"H ({H}) must be a positive multiple of Hg ({Hg})")
    if K <= 0 or (K & (K - 1)) != 0:
        raise ValueError(f"K ({K}) must be a positive power of two")
    if not (
        k.is_contiguous()
        and g.is_contiguous()
        and beta.is_contiguous()
        and A.is_contiguous()
    ):
        raise ValueError("k, g, beta, and A must be contiguous")
    num_chunks = int(chunk_indices.shape[0])
    if num_chunks == 0 or T == 0:
        return A
    extra = musa_lowering_options(
        k.device,
        exp2_vector_width=4,
        exp2_native=True,
        fp32_vector_width=4,
        lower_dead_tied_register_fences=True,
        mp31_vector_arithmetic=True,
    )
    L_buf = torch.empty((1, T, H, BT), dtype=torch.float32, device=k.device)
    Ai16_buf = torch.empty((1, T, H, 16), dtype=torch.float32, device=k.device)
    _qwen4_gdn_kkt_build_gqa_kernel[(num_chunks, Hg)](
        k,
        g,
        beta,
        L_buf,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        num_warps=4,
        num_stages=1,
        **extra,
    )
    _qwen4_gdn_solve_tril_16x16_kernel[(num_chunks * 4, H)](
        L_buf,
        Ai16_buf,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        BT=BT,
        num_warps=1,
        num_stages=1,
        **extra,
    )
    _qwen4_gdn_merge_16x16_to_64x64_kernel[(num_chunks, H)](
        L_buf,
        Ai16_buf,
        A,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        BT=BT,
        PREC=input_precision,
        num_warps=2,
        num_stages=1,
        **extra,
    )
    return A

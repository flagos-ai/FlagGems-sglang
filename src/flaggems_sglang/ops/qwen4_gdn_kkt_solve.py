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
def _qwen4_gdn_kkt_solve_gqa_kernel(
    k_ptr,
    g_ptr,
    beta_ptr,
    A_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    PREC: tl.constexpr,
):
    """Compute (I + tril(beta * exp(g_i - g_j) * K K^T))^(-1) for BT=64.

    Reuses the 10 16x16 K-Gram tiles across all G = H // Hg value heads sharing
    each key head, uses safe_exp2 (x <= 0), interleaved exact forward
    substitution on the four 16x16 diagonal blocks, and block-merge tl.dot for
    the six off-diagonal blocks.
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

    o16 = tl.arange(0, 16)
    ok = tl.arange(0, K)
    t1, t2, t3 = t0 + 16, t0 + 32, t0 + 48
    m0 = (t0 + o16) < seq_len
    m1 = (t1 + o16) < seq_len
    m2 = (t2 + o16) < seq_len
    m3 = (t3 + o16) < seq_len

    kb = k_ptr + (bos * Hg + i_hg) * K
    k0 = tl.load(
        kb + (t0 + o16)[:, None] * (Hg * K) + ok[None, :],
        mask=m0[:, None],
        other=0.0,
    )
    k1 = tl.load(
        kb + (t1 + o16)[:, None] * (Hg * K) + ok[None, :],
        mask=m1[:, None],
        other=0.0,
    )
    k2 = tl.load(
        kb + (t2 + o16)[:, None] * (Hg * K) + ok[None, :],
        mask=m2[:, None],
        other=0.0,
    )
    k3 = tl.load(
        kb + (t3 + o16)[:, None] * (Hg * K) + ok[None, :],
        mask=m3[:, None],
        other=0.0,
    )

    G00 = tl.dot(k0, tl.trans(k0))
    G11 = tl.dot(k1, tl.trans(k1))
    G22 = tl.dot(k2, tl.trans(k2))
    G33 = tl.dot(k3, tl.trans(k3))
    G10 = tl.dot(k1, tl.trans(k0))
    G20 = tl.dot(k2, tl.trans(k0))
    G21 = tl.dot(k2, tl.trans(k1))
    G30 = tl.dot(k3, tl.trans(k0))
    G31 = tl.dot(k3, tl.trans(k1))
    G32 = tl.dot(k3, tl.trans(k2))

    md = o16[:, None] > o16[None, :]
    eye = (o16[:, None] == o16[None, :]).to(tl.float32)
    z16 = tl.zeros((16, 16), dtype=A_ptr.dtype.element_ty)
    LOG2E: tl.constexpr = 1.4426950408889634

    # Runtime loop avoids Gx IR duplication in backend instruction selection.
    for r in range(0, G):
        i_h = i_hg * G + r
        gb = g_ptr + bos * H + i_h
        bb = beta_ptr + bos * H + i_h
        g0 = (
            tl.load(gb + (t0 + o16) * H, mask=m0, other=0.0).to(tl.float32)
            * LOG2E
        )
        g1 = (
            tl.load(gb + (t1 + o16) * H, mask=m1, other=0.0).to(tl.float32)
            * LOG2E
        )
        g2 = (
            tl.load(gb + (t2 + o16) * H, mask=m2, other=0.0).to(tl.float32)
            * LOG2E
        )
        g3 = (
            tl.load(gb + (t3 + o16) * H, mask=m3, other=0.0).to(tl.float32)
            * LOG2E
        )
        b0 = tl.load(bb + (t0 + o16) * H, mask=m0, other=0.0).to(tl.float32)
        b1 = tl.load(bb + (t1 + o16) * H, mask=m1, other=0.0).to(tl.float32)
        b2 = tl.load(bb + (t2 + o16) * H, mask=m2, other=0.0).to(tl.float32)
        b3 = tl.load(bb + (t3 + o16) * H, mask=m3, other=0.0).to(tl.float32)

        d00 = g0[:, None] - g0[None, :]
        d11 = g1[:, None] - g1[None, :]
        d22 = g2[:, None] - g2[None, :]
        d33 = g3[:, None] - g3[None, :]
        d10 = g1[:, None] - g0[None, :]
        d20 = g2[:, None] - g0[None, :]
        d21 = g2[:, None] - g1[None, :]
        d30 = g3[:, None] - g0[None, :]
        d31 = g3[:, None] - g1[None, :]
        d32 = g3[:, None] - g2[None, :]

        L00 = (
            tl.where(
                md & m0[:, None] & m0[None, :] & (d00 <= 0.0),
                G00 * tl.math.exp2(tl.where(d00 <= 0.0, d00, 0.0)),
                0.0,
            )
            * b0[:, None]
        )
        L11 = (
            tl.where(
                md & m1[:, None] & m1[None, :] & (d11 <= 0.0),
                G11 * tl.math.exp2(tl.where(d11 <= 0.0, d11, 0.0)),
                0.0,
            )
            * b1[:, None]
        )
        L22 = (
            tl.where(
                md & m2[:, None] & m2[None, :] & (d22 <= 0.0),
                G22 * tl.math.exp2(tl.where(d22 <= 0.0, d22, 0.0)),
                0.0,
            )
            * b2[:, None]
        )
        L33 = (
            tl.where(
                md & m3[:, None] & m3[None, :] & (d33 <= 0.0),
                G33 * tl.math.exp2(tl.where(d33 <= 0.0, d33, 0.0)),
                0.0,
            )
            * b3[:, None]
        )
        L10 = (
            tl.where(
                m1[:, None] & m0[None, :] & (d10 <= 0.0),
                G10 * tl.math.exp2(tl.where(d10 <= 0.0, d10, 0.0)),
                0.0,
            )
            * b1[:, None]
        )
        L20 = (
            tl.where(
                m2[:, None] & m0[None, :] & (d20 <= 0.0),
                G20 * tl.math.exp2(tl.where(d20 <= 0.0, d20, 0.0)),
                0.0,
            )
            * b2[:, None]
        )
        L21 = (
            tl.where(
                m2[:, None] & m1[None, :] & (d21 <= 0.0),
                G21 * tl.math.exp2(tl.where(d21 <= 0.0, d21, 0.0)),
                0.0,
            )
            * b2[:, None]
        )
        L30 = (
            tl.where(
                m3[:, None] & m0[None, :] & (d30 <= 0.0),
                G30 * tl.math.exp2(tl.where(d30 <= 0.0, d30, 0.0)),
                0.0,
            )
            * b3[:, None]
        )
        L31 = (
            tl.where(
                m3[:, None] & m1[None, :] & (d31 <= 0.0),
                G31 * tl.math.exp2(tl.where(d31 <= 0.0, d31, 0.0)),
                0.0,
            )
            * b3[:, None]
        )
        L32 = (
            tl.where(
                m3[:, None] & m2[None, :] & (d32 <= 0.0),
                G32 * tl.math.exp2(tl.where(d32 <= 0.0, d32, 0.0)),
                0.0,
            )
            * b3[:, None]
        )

        # Interleaved exact forward substitution on four 16x16 diagonal blocks.
        Ai00 = -L00
        Ai11 = -L11
        Ai22 = -L22
        Ai33 = -L33
        for i in range(2, 16):
            row_m = (o16 == i)[:, None]
            lt_m = (o16 < i)[:, None]
            r0 = tl.sum(tl.where(row_m, L00, 0.0), axis=0)
            r1 = tl.sum(tl.where(row_m, L11, 0.0), axis=0)
            r2 = tl.sum(tl.where(row_m, L22, 0.0), axis=0)
            r3 = tl.sum(tl.where(row_m, L33, 0.0), axis=0)
            u0 = tl.sum(tl.where(lt_m, r0[:, None] * Ai00, 0.0), axis=0)
            u1 = tl.sum(tl.where(lt_m, r1[:, None] * Ai11, 0.0), axis=0)
            u2 = tl.sum(tl.where(lt_m, r2[:, None] * Ai22, 0.0), axis=0)
            u3 = tl.sum(tl.where(lt_m, r3[:, None] * Ai33, 0.0), axis=0)
            Ai00 = tl.where(row_m, Ai00 - u0[None, :], Ai00)
            Ai11 = tl.where(row_m, Ai11 - u1[None, :], Ai11)
            Ai22 = tl.where(row_m, Ai22 - u2[None, :], Ai22)
            Ai33 = tl.where(row_m, Ai33 - u3[None, :], Ai33)
        Ai00 = Ai00 + eye
        Ai11 = Ai11 + eye
        Ai22 = Ai22 + eye
        Ai33 = Ai33 + eye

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

        Ab = A_ptr + (bos * H + i_h) * BT
        a_ty = A_ptr.dtype.element_ty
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
    _qwen4_gdn_kkt_solve_gqa_kernel[(num_chunks, Hg)](
        k,
        g,
        beta,
        A,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        PREC=input_precision,
        num_warps=1,
        num_stages=1,
        **extra,
    )
    return A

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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

"""context_attention — Prefill/context-stage scaled dot-product attention.

Computes multi-head attention for packed variable-length sequences (causal or
non-causal). Inputs are in *packed* format: all sequences are concatenated
along the token dimension, and b_start_loc / b_seq_len mark each sequence's
slice.

Semantics (matches the PyTorch reference exactly):

    q, k, v: [total_tokens, num_heads, head_dim]
    b_start_loc: [batch]  — start token index for each sequence
    b_seq_len:   [batch]  — number of tokens in each sequence
    max_input_len: int    — max sequence length (reserved for temp allocation)
    is_causal: bool       — apply causal (lower-triangular) mask

    for i in range(batch):
        start = b_start_loc[i]
        end   = start + b_seq_len[i]
        # transpose to [num_heads, seq_len, head_dim] for SDPA
        qi = q[start:end].permute(1, 0, 2).float()
        ki = k[start:end].permute(1, 0, 2).float()
        vi = v[start:end].permute(1, 0, 2).float()
        out[start:end] = F.scaled_dot_product_attention(
            qi, ki, vi, is_causal=is_causal
        ).permute(1, 0, 2)

    return out   # [total_tokens, num_heads, head_dim]  float32

This kernel is written in portable Triton only. It must NOT call any
pre-compiled / vendor-specific cached operator — the whole computation is done
inside the Triton kernel so it is portable across supported chips.

Optimization strategy (v1, tuned for Ascend 910B4):
    One program per (sequence, head, query-tile) triple instead of a
    persistent (seq, head) work queue. For bs=1 the old grid exposed only
    num_heads=32 programs while 480 more could run; the m-tile axis is now
    parallel too. The key/value loop is split into a mask-free phase over
    tiles that are entirely valid (below the causal diagonal, or all full
    tiles in the non-causal case) and a masked phase for the single
    diagonal/boundary tile, removing most tl.where / max / exp work from the
    hot loop. BLOCK_M=BLOCK_N=128 with 8 warps fits the UB budget.
"""

import math

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

BLOCK_M = 128  # query tile size  (rows of the attention matrix per program)
BLOCK_N = 128  # key/value tile size (columns scanned per inner loop)
NUM_WARPS = 8
GRID_CAP = 65535  # Ascend grid-product limit


@triton.jit
def _context_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    b_start_loc_ptr,
    b_seq_len_ptr,
    num_heads,
    head_dim,
    sm_scale,
    is_causal,
    batch,
    num_m_tiles,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ot,
    stride_oh,
    stride_od,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per-(seq, head, m-tile) flash-attention kernel.

    Each program handles one BLOCK_M query rows block of one (seq, head).
    The key/value scan is two-phase: full tiles run without any masking,
    the boundary tile (last partial tile and, when causal, the diagonal
    tile) applies the causal / padding masks.
    """
    pid = tl.program_id(0)
    item = pid // num_m_tiles
    m_tile = pid % num_m_tiles

    seq_id = item // num_heads
    head_id = item % num_heads
    seq_start = tl.load(b_start_loc_ptr + seq_id).to(tl.int32)
    seq_length = tl.load(b_seq_len_ptr + seq_id).to(tl.int32)

    m_start = m_tile * BLOCK_M
    if m_start < seq_length:
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seq_length

        q_base = q_ptr + seq_start * stride_qt + head_id * stride_qh
        k_base = k_ptr + seq_start * stride_kt + head_id * stride_kh
        v_base = v_ptr + seq_start * stride_vt + head_id * stride_vh
        o_base = out_ptr + seq_start * stride_ot + head_id * stride_oh

        # Load Q tile: [BLOCK_M, BLOCK_D]
        q_ptrs = (
            q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        )
        q_tile = tl.load(
            q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0
        ).to(tl.float32)

        # Running max and denominator for online softmax
        m_i = tl.full([BLOCK_M], value=-1e9, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        if is_causal:
            n_end = tl.minimum(m_start + BLOCK_M, seq_length)
            # tiles entirely below the diagonal need no causal mask
            n_full = m_start - (m_start % BLOCK_N)
        else:
            n_end = seq_length
            n_full = n_end - (n_end % BLOCK_N)

        # --- Phase 1: full, unmasked tiles ---
        for n_start in range(0, n_full, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            k_ptrs = (
                k_base
                + offs_n[:, None] * stride_kt
                + offs_d[None, :] * stride_kd
            )
            k_tile = tl.load(k_ptrs).to(tl.float32)

            qk = tl.dot(q_tile, tl.trans(k_tile)) * sm_scale

            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp(m_i - m_new)
            p = tl.math.exp(qk - m_new[:, None])

            v_ptrs = (
                v_base
                + offs_n[:, None] * stride_vt
                + offs_d[None, :] * stride_vd
            )
            v_tile = tl.load(v_ptrs).to(tl.float32)

            acc = acc * alpha[:, None] + tl.dot(
                p.to(v_tile.dtype), v_tile
            ).to(tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # --- Phase 2: masked boundary tile(s) ---
        for n_start in range(n_full, n_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_end

            k_ptrs = (
                k_base
                + offs_n[:, None] * stride_kt
                + offs_d[None, :] * stride_kd
            )
            k_tile = tl.load(
                k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0
            ).to(tl.float32)

            qk = tl.dot(q_tile, tl.trans(k_tile)) * sm_scale

            if is_causal:
                causal_mask = offs_m[:, None] >= offs_n[None, :]
                qk = tl.where(causal_mask, qk, -1e9)

            # Padding mask for key positions beyond the sequence
            qk = tl.where(mask_n[None, :], qk, -1e9)

            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp(m_i - m_new)
            p = tl.math.exp(qk - m_new[:, None])

            v_ptrs = (
                v_base
                + offs_n[:, None] * stride_vt
                + offs_d[None, :] * stride_vd
            )
            v_tile = tl.load(
                v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0
            ).to(tl.float32)

            acc = acc * alpha[:, None] + tl.dot(
                p.to(v_tile.dtype), v_tile
            ).to(tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # Normalise
        acc = acc / l_i[:, None]

        # Store output tile: [BLOCK_M, BLOCK_D]
        o_ptrs = (
            o_base + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, acc, mask=mask_m[:, None] & mask_d[None, :])


def context_attention(
    q, k, v, b_start_loc, b_seq_len, max_input_len, is_causal
):
    """Context-stage attention over packed variable-length sequences.

    Args:
        q, k, v:       [total_tokens, num_heads, head_dim] — packed input.
        b_start_loc:   [batch] int32 — start token index per sequence.
        b_seq_len:     [batch] int32 — sequence lengths.
        max_input_len: int — max sequence length (used for tile planning).
        is_causal:     bool — if True, apply causal mask.

    Returns:
        out: [total_tokens, num_heads, head_dim] float32.
    """
    total_tokens, num_heads, head_dim = q.shape
    batch = b_seq_len.shape[0]

    out = torch.zeros(
        total_tokens, num_heads, head_dim, device=q.device, dtype=torch.float32
    )

    sm_scale = 1.0 / math.sqrt(head_dim)

    # Smallest power-of-two >= head_dim for constexpr tile
    block_d = 1
    while block_d < head_dim:
        block_d *= 2

    max_len = int(max_input_len) if max_input_len else 0
    if max_len <= 0:
        max_len = int(b_seq_len.max().item()) if batch > 0 else 0
    if max_len <= 0 or total_tokens == 0:
        return out

    num_m_tiles = (max_len + BLOCK_M - 1) // BLOCK_M
    total_tiles = batch * num_heads * num_m_tiles
    grid = (min(total_tiles, GRID_CAP),)

    _context_attn_kernel[grid](
        q,
        k,
        v,
        out,
        b_start_loc,
        b_seq_len,
        num_heads,
        head_dim,
        sm_scale,
        1 if is_causal else 0,
        batch,
        num_m_tiles,
        # q strides
        q.stride(0),
        q.stride(1),
        q.stride(2),
        # k strides
        k.stride(0),
        k.stride(1),
        k.stride(2),
        # v strides
        v.stride(0),
        v.stride(1),
        v.stride(2),
        # out strides
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=block_d,
        num_warps=NUM_WARPS,
    )

    return out


__all__ = ["context_attention"]

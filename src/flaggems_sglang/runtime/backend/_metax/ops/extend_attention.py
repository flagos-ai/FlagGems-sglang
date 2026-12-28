# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MetaX Triton implementation of attention/extend_attention.

Replaces the generic prefix-gather pass + IEEE PV matmul with a single-pass
GQA-packed FlashAttention kernel tuned for MetaX GPUs:
- Reads cached prefix K/V directly through ``kv_indices`` (no prefix copy).
- Packs all query heads of a KV group into each ``BLOCK_M`` tile so every
  K/V tile is loaded once per KV head instead of once per query head.
- Loads K as contiguous ``[BLOCK_N, BLOCK_D]`` tiles (coalesced vector loads)
  followed by ``tl.trans(k)`` and native 16-bit ``tl.dot(..., allow_tf32=False)``
  with ``tl.math.exp2`` online softmax.
- Fits 2-stage software pipelining within MetaX per-AP shared memory using
  ``BLOCK_N=16`` for ``head_dim > 64`` (and ``BLOCK_N=32`` for ``head_dim <= 64``),
  switching to ``BLOCK_M=32, num_warps=2`` for high-batch short sequences.
- Falls back cleanly to the generic implementation for unsupported dtypes,
  head dimensions, group sizes, or non-unit inner strides.
"""

import math

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.extend_attention import extend_attention as _generic

_LOG2E = 1.4426950408889634
_MAX_PACKED_GROUP = 16
_MAX_I32_OFFSET = (1 << 31) - 1


@triton.jit
def _extend_attention_metax_kernel(
    q_ptr,
    ke_ptr,
    ve_ptr,
    kb_ptr,
    vb_ptr,
    out_ptr,
    qo_ptr,
    kvp_ptr,
    kvi_ptr,
    qk_scale,
    buffer_tokens,
    stride_q_t,
    stride_q_h,
    stride_ke_t,
    stride_ke_h,
    stride_ve_t,
    stride_ve_h,
    stride_kb_t,
    stride_kb_h,
    stride_vb_t,
    stride_vb_h,
    stride_o_t,
    stride_o_h,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    SPLIT_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    kv_head = tl.program_id(1)
    seq_id = tl.program_id(2)

    TOKENS: tl.constexpr = BLOCK_M // GROUP_SIZE
    q_start = tl.load(qo_ptr + seq_id)
    q_end = tl.load(qo_ptr + seq_id + 1)
    extend_len = q_end - q_start
    num_m = tl.cdiv(extend_len, TOKENS)
    if pid_m >= num_m:
        return

    # Schedule longer causal blocks first to improve wave load balance.
    m_block = num_m - 1 - pid_m
    tok_start = m_block * TOKENS

    prefix_start = tl.load(kvp_ptr + seq_id)
    prefix_end = tl.load(kvp_ptr + seq_id + 1)
    prefix_len = prefix_end - prefix_start

    r = tl.arange(0, BLOCK_M)
    r_tok = tok_start + (r // GROUP_SIZE)
    r_head = kv_head * GROUP_SIZE + (r % GROUP_SIZE)
    row_ok = (r < TOKENS * GROUP_SIZE) & (r_tok < extend_len)

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    if EVEN_D:
        q = tl.load(
            q_ptr
            + (q_start + r_tok)[:, None] * stride_q_t
            + r_head[:, None] * stride_q_h
            + offs_d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    else:
        mask_d = offs_d < HEAD_DIM
        q = tl.load(
            q_ptr
            + (q_start + r_tok)[:, None] * stride_q_t
            + r_head[:, None] * stride_q_h
            + offs_d[None, :],
            mask=row_ok[:, None] & mask_d[None, :],
            other=0.0,
        )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    kb_base = kb_ptr + kv_head * stride_kb_h
    vb_base = vb_ptr + kv_head * stride_vb_h
    ke_base = ke_ptr + q_start * stride_ke_t + kv_head * stride_ke_h
    ve_base = ve_ptr + q_start * stride_ve_t + kv_head * stride_ve_h

    # Phase 1: attend to cached prefix tokens directly via kv_indices.
    for k_start in range(0, prefix_len, BLOCK_N):
        k_pos = k_start + offs_n
        k_valid = k_pos < prefix_len
        rows = tl.load(kvi_ptr + prefix_start + k_pos, mask=k_valid, other=0)
        rows = tl.where(rows < 0, rows + buffer_tokens, rows)
        if EVEN_D:
            k = tl.load(
                kb_base + rows[:, None] * stride_kb_t + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            )
        else:
            mask_d = offs_d < HEAD_DIM
            k = tl.load(
                kb_base + rows[:, None] * stride_kb_t + offs_d[None, :],
                mask=k_valid[:, None] & mask_d[None, :],
                other=0.0,
            )
        qk = tl.dot(q, tl.trans(k), allow_tf32=False) * qk_scale
        qk = tl.where(k_valid[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if EVEN_D:
            v = tl.load(
                vb_base + rows[:, None] * stride_vb_t + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            )
        else:
            mask_d = offs_d < HEAD_DIM
            v = tl.load(
                vb_base + rows[:, None] * stride_vb_t + offs_d[None, :],
                mask=k_valid[:, None] & mask_d[None, :],
                other=0.0,
            )
        acc = tl.dot(p.to(v.dtype), v, acc, allow_tf32=False)
        m_i = m_new

    # Phase 2: attend causally to extend tokens.
    diag_end = tl.minimum(tok_start + TOKENS, extend_len)
    if SPLIT_CAUSAL:
        full_end = tl.minimum(tok_start, extend_len)
        for k_start in range(0, full_end, BLOCK_N):
            k_pos = k_start + offs_n
            k_valid = k_pos < full_end
            if EVEN_D:
                k = tl.load(
                    ke_base + k_pos[:, None] * stride_ke_t + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < HEAD_DIM
                k = tl.load(
                    ke_base + k_pos[:, None] * stride_ke_t + offs_d[None, :],
                    mask=k_valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * qk_scale
            qk = tl.where(k_valid[None, :], qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if EVEN_D:
                v = tl.load(
                    ve_base + k_pos[:, None] * stride_ve_t + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < HEAD_DIM
                v = tl.load(
                    ve_base + k_pos[:, None] * stride_ve_t + offs_d[None, :],
                    mask=k_valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
            acc = tl.dot(p.to(v.dtype), v, acc, allow_tf32=False)
            m_i = m_new

        for k_start in range(full_end, diag_end, BLOCK_N):
            k_pos = k_start + offs_n
            k_valid = k_pos < extend_len
            if EVEN_D:
                k = tl.load(
                    ke_base + k_pos[:, None] * stride_ke_t + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < HEAD_DIM
                k = tl.load(
                    ke_base + k_pos[:, None] * stride_ke_t + offs_d[None, :],
                    mask=k_valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * qk_scale
            causal = k_valid[None, :] & (k_pos[None, :] <= r_tok[:, None])
            qk = tl.where(causal, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - safe_m)
            p = tl.math.exp2(qk - safe_m[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if EVEN_D:
                v = tl.load(
                    ve_base + k_pos[:, None] * stride_ve_t + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < HEAD_DIM
                v = tl.load(
                    ve_base + k_pos[:, None] * stride_ve_t + offs_d[None, :],
                    mask=k_valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
            acc = tl.dot(p.to(v.dtype), v, acc, allow_tf32=False)
            m_i = m_new
    else:
        for k_start in range(0, diag_end, BLOCK_N):
            k_pos = k_start + offs_n
            k_valid = k_pos < extend_len
            if EVEN_D:
                k = tl.load(
                    ke_base + k_pos[:, None] * stride_ke_t + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < HEAD_DIM
                k = tl.load(
                    ke_base + k_pos[:, None] * stride_ke_t + offs_d[None, :],
                    mask=k_valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * qk_scale
            causal = k_valid[None, :] & (k_pos[None, :] <= r_tok[:, None])
            qk = tl.where(causal, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - safe_m)
            p = tl.math.exp2(qk - safe_m[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if EVEN_D:
                v = tl.load(
                    ve_base + k_pos[:, None] * stride_ve_t + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < HEAD_DIM
                v = tl.load(
                    ve_base + k_pos[:, None] * stride_ve_t + offs_d[None, :],
                    mask=k_valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
            acc = tl.dot(p.to(v.dtype), v, acc, allow_tf32=False)
            m_i = m_new

    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    if EVEN_D:
        tl.store(
            out_ptr
            + (q_start + r_tok)[:, None] * stride_o_t
            + r_head[:, None] * stride_o_h
            + offs_d[None, :],
            out,
            mask=row_ok[:, None],
        )
    else:
        mask_d = offs_d < HEAD_DIM
        tl.store(
            out_ptr
            + (q_start + r_tok)[:, None] * stride_o_t
            + r_head[:, None] * stride_o_h
            + offs_d[None, :],
            out,
            mask=row_ok[:, None] & mask_d[None, :],
        )


def _fits_int32_offsets(tensor: torch.Tensor) -> bool:
    if tensor.numel() == 0:
        return True
    max_off = 0
    for dim, stride in zip(tensor.shape, tensor.stride()):
        if dim > 1:
            max_off += (dim - 1) * abs(stride)
    return max_off < _MAX_I32_OFFSET


def _can_use_fast_path(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    batch_size: int,
    max_len_extend: int,
) -> bool:
    tensors = (q_extend, k_extend, v_extend, k_buffer, v_buffer)
    if (
        batch_size <= 0
        or batch_size > 65535
        or max_len_extend <= 0
        or not q_extend.is_cuda
    ):
        return False
    dtype = q_extend.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if any(t.dtype != dtype or t.stride(-1) != 1 for t in tensors):
        return False
    num_heads, head_dim = q_extend.shape[1], q_extend.shape[2]
    num_kv_heads = k_extend.shape[1]
    if (
        num_kv_heads <= 0
        or num_heads % num_kv_heads != 0
        or head_dim <= 0
        or head_dim > 256
        or v_extend.shape[-1] != head_dim
        or v_buffer.shape[-1] != head_dim
    ):
        return False
    group_size = num_heads // num_kv_heads
    max_group = 8 if head_dim > 128 else _MAX_PACKED_GROUP
    if group_size < 1 or group_size > max_group:
        return False
    if k_buffer.shape[0] >= _MAX_I32_OFFSET:
        return False
    return all(_fits_int32_offsets(t) for t in tensors)


def extend_attention(
    q_extend,
    k_extend,
    v_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_len_extend,
):
    total_extend, num_heads, head_dim = q_extend.shape
    batch_size = qo_indptr.numel() - 1
    if batch_size <= 0 or total_extend == 0:
        return torch.zeros_like(q_extend, dtype=torch.float32)

    max_len = int(max_len_extend)
    if not _can_use_fast_path(
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        batch_size,
        max_len,
    ):
        return _generic(
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            max_len_extend,
        )

    device = q_extend.device
    num_kv_heads = k_extend.shape[1]
    group_size = num_heads // num_kv_heads
    qo = qo_indptr.to(device=device, dtype=torch.int32).contiguous()
    kvp = kv_indptr.to(device=device, dtype=torch.int32).contiguous()
    kvi = kv_indices.to(device=device, dtype=torch.int32).contiguous()

    block_d = max(16, triton.next_power_of_2(head_dim))
    num_stages = 2
    if head_dim > 128:
        block_m, block_n, num_warps, split_causal = 32, 16, 4, True
    elif head_dim <= 64:
        block_m, block_n, num_warps, split_causal = 64, 32, 4, True
    elif (
        batch_size * num_kv_heads >= 512 and max_len <= 512 and group_size <= 8
    ):
        block_m, block_n, num_warps, split_causal = 32, 16, 2, False
    else:
        block_m, block_n, num_warps, split_causal = 64, 16, 4, True

    tokens = block_m // group_size
    grid_m = max(1, triton.cdiv(max_len, tokens))
    output = torch.empty_like(q_extend, dtype=torch.float32)

    _extend_attention_metax_kernel[(grid_m, num_kv_heads, batch_size)](
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        output,
        qo,
        kvp,
        kvi,
        _LOG2E / math.sqrt(head_dim),
        k_buffer.shape[0],
        q_extend.stride(0),
        q_extend.stride(1),
        k_extend.stride(0),
        k_extend.stride(1),
        v_extend.stride(0),
        v_extend.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        output.stride(0),
        output.stride(1),
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        EVEN_D=(block_d == head_dim),
        SPLIT_CAUSAL=split_causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output


__all__ = ["extend_attention"]

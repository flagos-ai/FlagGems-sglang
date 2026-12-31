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

"""Triton implementation of rope/triton_mrope_fused (GCU-adapted).

Semantics (mirrors SGLang v0.5.18 ``triton_mrope_fused``): for each pair index
``i < rotary_dim // 2`` the position axis is chosen by
``mrope_interleaved`` / ``mrope_interleaved_glm`` + ``axis_map`` (or the
contiguous ``mrope_section`` t/h/w blocks); the channel pair is either
NeoX-style (``i`` with ``i + rotary_dim // 2``) or adjacent even/odd lanes.
Q and K are rotated in place in float32 and ``None`` is returned. Only the
first ``rotary_dim`` channels of each head are read/written, so partial-rotary
tails and row padding are untouched; all row strides come from the tensors.

GCU adaptation notes (2026-11-07 20:22 toolchain, follows the
``ernie45_rope_fused`` / ``sglang_fl_rotary_embedding`` templates):
* Flat fast path: each program owns ``TPP`` consecutive tokens; the 1D index
  space ``m`` enumerates (token, pair) with ``t = m >> log2(half)`` and
  ``p = m & (half - 1)``; the axis/position gather is a single 1D gather from
  ``positions[row * num_tokens + tok]`` (the row is derived from the lane's
  axis). Same-base offset pairs (x1/x2, stores) are defeated by passing each
  tensor through independent pointer arguments; ``sin`` uses an offset view of
  the cache (``cos_sin_cache[:, half:]``).
* Because the rotation is in place, the anchored-tail overwrite trick would
  re-rotate already-rotated tokens. A token mask (``tok < num_tokens``) is
  used instead (same choice as ``sglang_fl_rotary_embedding``).
* ``num_tokens`` is a runtime argument so one compiled kernel serves every
  token count per (TPP bucket, shape constants).
* The fallback is a per-token strided kernel (1D masked lanes) for non-float
  or mixed dtypes and non-power-of-two half.
* ``positions`` is normalized to a contiguous int32 tensor (the kernels
  address positions with 4-byte elements so correctness does not depend on the
  ``TORCH_GCU_ENABLE_INT64_AND_UINT64`` storage mode). Row-padded Q/K/cache
  views are addressed through their real ``stride(0)`` and are never copied,
  since the write-back must land in the caller's storage.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.triton_mrope_fused import (
    _validate_mrope_inputs,
)


@triton.jit
def _mrope_qk_flat_kernel(
    q_ld1_ptr,
    q_ld2_ptr,
    q_st1_ptr,
    q_st2_ptr,
    k_ld1_ptr,
    k_ld2_ptr,
    k_st1_ptr,
    k_st2_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    axis_map_ptr,
    num_tokens,
    RS_Q: tl.constexpr,
    RS_K: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    LOG_HALF: tl.constexpr,
    HALF: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GLM: tl.constexpr,
    NEOX: tl.constexpr,
    TPP: tl.constexpr,
    N_M: tl.constexpr,
):
    pid = tl.program_id(0)
    tok0 = pid * TPP
    m = tl.arange(0, N_M)
    t = m >> LOG_HALF
    p = m & (HALF - 1)
    tok = tok0 + t
    tm = tok < num_tokens

    if INTERLEAVED:
        if GLM:
            axis = tl.load(axis_map_ptr + p, mask=tm, other=0)
            axis_valid = (axis == 0) | (axis == 1) | (axis == 2)
            load_mask = tm & axis_valid
        else:
            h_mask = ((p % 3) == 1) & (p <= 3 * SECTION_H)
            w_mask = ((p % 3) == 2) & (p <= 3 * SECTION_W)
            axis = tl.where(h_mask, 1, tl.where(w_mask, 2, 0))
            load_mask = tm
    else:
        axis = tl.where(
            p < SECTION_T,
            0,
            tl.where(p < SECTION_T + SECTION_H, 1, 2),
        )
        load_mask = tm

    pos_sel = tl.load(
        positions_ptr + axis * num_tokens + tok, mask=load_mask, other=0
    )
    cos = tl.load(
        cos_ptr + pos_sel * CACHE_STRIDE + p, mask=load_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        sin_ptr + pos_sel * CACHE_STRIDE + p, mask=load_mask, other=0.0
    ).to(tl.float32)

    if NEOX:
        q_lo = tok * RS_Q + p
        q_hi = q_lo + HALF
        k_lo = tok * RS_K + p
        k_hi = k_lo + HALF
    else:
        q_lo = tok * RS_Q + 2 * p
        q_hi = q_lo + 1
        k_lo = tok * RS_K + 2 * p
        k_hi = k_lo + 1

    for h in range(0, NUM_Q_HEADS):
        lo = q_lo + h * HEAD_SIZE
        hi = q_hi + h * HEAD_SIZE
        x1 = tl.load(q_ld1_ptr + lo, mask=tm, other=0.0).to(tl.float32)
        x2 = tl.load(q_ld2_ptr + hi, mask=tm, other=0.0).to(tl.float32)
        tl.store(
            q_st1_ptr + lo,
            (x1 * cos - x2 * sin).to(q_st1_ptr.dtype.element_ty),
            mask=tm,
        )
        tl.store(
            q_st2_ptr + hi,
            (x2 * cos + x1 * sin).to(q_st2_ptr.dtype.element_ty),
            mask=tm,
        )

    for h in range(0, NUM_K_HEADS):
        lo = k_lo + h * HEAD_SIZE
        hi = k_hi + h * HEAD_SIZE
        x1 = tl.load(k_ld1_ptr + lo, mask=tm, other=0.0).to(tl.float32)
        x2 = tl.load(k_ld2_ptr + hi, mask=tm, other=0.0).to(tl.float32)
        tl.store(
            k_st1_ptr + lo,
            (x1 * cos - x2 * sin).to(k_st1_ptr.dtype.element_ty),
            mask=tm,
        )
        tl.store(
            k_st2_ptr + hi,
            (x2 * cos + x1 * sin).to(k_st2_ptr.dtype.element_ty),
            mask=tm,
        )


@triton.jit
def _mrope_qk_strided_kernel(
    q_ld1_ptr,
    q_ld2_ptr,
    q_st1_ptr,
    q_st2_ptr,
    k_ld1_ptr,
    k_ld2_ptr,
    k_st1_ptr,
    k_st2_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    axis_map_ptr,
    num_tokens,
    q_stride,
    k_stride,
    CACHE_STRIDE: tl.constexpr,
    HALF: tl.constexpr,
    HALF_B: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GLM: tl.constexpr,
    NEOX: tl.constexpr,
):
    token = tl.program_id(0)
    pair = tl.arange(0, HALF_B)
    lm = pair < HALF

    if INTERLEAVED:
        if GLM:
            axis = tl.load(axis_map_ptr + pair, mask=lm, other=0)
            axis_valid = (axis == 0) | (axis == 1) | (axis == 2)
            load_mask = lm & axis_valid
        else:
            h_mask = (pair % 3 == 1) & (pair <= 3 * SECTION_H)
            w_mask = (pair % 3 == 2) & (pair <= 3 * SECTION_W)
            axis = tl.where(h_mask, 1, tl.where(w_mask, 2, 0))
            load_mask = lm
    else:
        axis = tl.where(
            pair < SECTION_T,
            0,
            tl.where(pair < SECTION_T + SECTION_H, 1, 2),
        )
        load_mask = lm

    if NEOX:
        lo_off = pair
        hi_off = HALF + pair
    else:
        lo_off = 2 * pair
        hi_off = 2 * pair + 1

    for tok in range(token, num_tokens, 65535):
        pos_sel = tl.load(
            positions_ptr + axis * num_tokens + tok,
            mask=load_mask,
            other=0,
        )
        cos = tl.load(
            cos_ptr + pos_sel * CACHE_STRIDE + pair,
            mask=load_mask,
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + pos_sel * CACHE_STRIDE + pair,
            mask=load_mask,
            other=0.0,
        ).to(tl.float32)

        q_row = tok * q_stride
        k_row = tok * k_stride
        for h in range(0, NUM_Q_HEADS):
            base = q_row + h * HEAD_SIZE
            x1 = tl.load(q_ld1_ptr + base + lo_off, mask=lm, other=0.0).to(
                tl.float32
            )
            x2 = tl.load(q_ld2_ptr + base + hi_off, mask=lm, other=0.0).to(
                tl.float32
            )
            tl.store(
                q_st1_ptr + base + lo_off,
                (x1 * cos - x2 * sin).to(q_st1_ptr.dtype.element_ty),
                mask=lm,
            )
            tl.store(
                q_st2_ptr + base + hi_off,
                (x2 * cos + x1 * sin).to(q_st2_ptr.dtype.element_ty),
                mask=lm,
            )
        for h in range(0, NUM_K_HEADS):
            base = k_row + h * HEAD_SIZE
            x1 = tl.load(k_ld1_ptr + base + lo_off, mask=lm, other=0.0).to(
                tl.float32
            )
            x2 = tl.load(k_ld2_ptr + base + hi_off, mask=lm, other=0.0).to(
                tl.float32
            )
            tl.store(
                k_st1_ptr + base + lo_off,
                (x1 * cos - x2 * sin).to(k_st1_ptr.dtype.element_ty),
                mask=lm,
            )
            tl.store(
                k_st2_ptr + base + hi_off,
                (x2 * cos + x1 * sin).to(k_st2_ptr.dtype.element_ty),
                mask=lm,
            )


def _pow2_floor(n):
    n = max(int(n), 1)
    return 1 << (n.bit_length() - 1)


def _flat_launch_config(num_tokens, half):
    """(TPP, num_warps) for the flat kernel: ~48-96 programs on the card."""
    tpp = 64
    while tpp > 4 and tpp * 48 > num_tokens:
        tpp //= 2
    tpp = min(tpp, _pow2_floor(num_tokens))
    while tpp > 1 and tpp * half > 8192:
        tpp //= 2
    if tpp * half > 8192:
        return None
    return tpp, 2


def triton_mrope_fused(
    q,
    k,
    cos_sin_cache,
    positions,
    mrope_section,
    head_size,
    rotary_dim,
    mrope_interleaved,
    mrope_interleaved_glm,
    is_neox_style,
    axis_map=None,
):
    _validate_mrope_inputs(
        q,
        k,
        cos_sin_cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
        mrope_interleaved,
        mrope_interleaved_glm,
        is_neox_style,
        axis_map,
    )
    num_tokens = q.shape[0]
    num_q_heads = q.shape[1] // head_size
    num_k_heads = k.shape[1] // head_size
    if num_tokens == 0 or (num_q_heads == 0 and num_k_heads == 0):
        return None

    # int32 normalization (fused_pack_qkv / gather_spec_extras house style):
    # the kernels address positions with 4-byte elements, so the layout must
    # not depend on the TORCH_GCU_ENABLE_INT64_AND_UINT64 storage mode.
    positions_i32 = positions.to(torch.int32).contiguous()
    if mrope_interleaved_glm:
        axis_ptr = axis_map.to(torch.int32).contiguous()
    elif axis_map is not None:
        axis_ptr = axis_map
    else:
        axis_ptr = positions_i32

    half = rotary_dim // 2
    section_t = int(mrope_section[0])
    section_h = int(mrope_section[1])
    section_w = int(mrope_section[2])
    cache_stride = cos_sin_cache.stride(0)
    q_stride = q.stride(0)
    k_stride = k.stride(0)
    sin_view = cos_sin_cache[:, half:]
    use_flat = (
        q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k.dtype == q.dtype
        and half >= 1
        and (half & (half - 1)) == 0
    )
    if use_flat:
        cfg = _flat_launch_config(num_tokens, half)
        if cfg is not None:
            tpp, num_warps = cfg
            grid_n = (num_tokens + tpp - 1) // tpp
            if (
                grid_n <= 65535
                and num_tokens * max(q_stride, k_stride) < 2**31
                and int(cos_sin_cache.shape[0]) * cache_stride < 2**31
            ):
                _mrope_qk_flat_kernel[(grid_n,)](
                    q,
                    q,
                    q,
                    q,
                    k,
                    k,
                    k,
                    k,
                    cos_sin_cache,
                    sin_view,
                    positions_i32,
                    axis_ptr,
                    num_tokens,
                    RS_Q=q_stride,
                    RS_K=k_stride,
                    CACHE_STRIDE=cache_stride,
                    LOG_HALF=half.bit_length() - 1,
                    HALF=half,
                    SECTION_T=section_t,
                    SECTION_H=section_h,
                    SECTION_W=section_w,
                    NUM_Q_HEADS=num_q_heads,
                    NUM_K_HEADS=num_k_heads,
                    HEAD_SIZE=head_size,
                    INTERLEAVED=bool(mrope_interleaved),
                    GLM=bool(mrope_interleaved_glm),
                    NEOX=bool(is_neox_style),
                    TPP=tpp,
                    N_M=tpp * half,
                    num_warps=num_warps,
                )
                return None

    half_b = max(triton.next_power_of_2(max(half, 1)), 2)
    grid = (min(num_tokens, 65535),)
    _mrope_qk_strided_kernel[grid](
        q,
        q,
        q,
        q,
        k,
        k,
        k,
        k,
        cos_sin_cache,
        sin_view,
        positions_i32,
        axis_ptr,
        num_tokens,
        q_stride,
        k_stride,
        CACHE_STRIDE=cache_stride,
        HALF=half,
        HALF_B=half_b,
        SECTION_T=section_t,
        SECTION_H=section_h,
        SECTION_W=section_w,
        NUM_Q_HEADS=num_q_heads,
        NUM_K_HEADS=num_k_heads,
        HEAD_SIZE=head_size,
        INTERLEAVED=bool(mrope_interleaved),
        GLM=bool(mrope_interleaved_glm),
        NEOX=bool(is_neox_style),
        num_warps=4,
    )
    return None


__all__ = ["triton_mrope_fused"]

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

"""triton_mrope_fused — multimodal rotary position embedding for Q and K.

Rotates the first ``rotary_dim`` channels of every head of q and k with the
neox-style (non-interleaved) M-RoPE scheme: each half-rotary pair selects its
position row from one of three axes (temporal / height / width) according to
``mrope_section``. Channels beyond ``rotary_dim`` are copied through.

    q: [T, n_qh * head_size], k: [T, n_kh * head_size]
    cos_sin_cache: [max_pos, rotary_dim]
    positions: [3, T] int64
    mrope_section: [t, h, w] with t + h + w == rotary_dim // 2

Returns (q_out, k_out) with the same shapes as the inputs.

Optimization strategy (v1, tuned for Ascend 910B4):
    A single kernel launch covers both q and k: each program handles a tile of
    BLOCK_TOKENS tokens, loads the three axis positions once, builds the
    [tokens, pairs] cos/sin tables and applies the rotation to the q heads
    ([BLOCK_TOKENS, Q_HEADS, pairs]) and the k heads
    ([BLOCK_TOKENS, K_HEADS, pairs]) in the same program. This halves the
    position/cache traffic versus two per-token launches and removes one
    dispatch. The tail (channels beyond rotary_dim) is copied in the same
    kernel. BLOCK_TOKENS=16 with 8 warps fits the UB budget.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY

BLOCK_TOKENS = 16
NUM_WARPS = 8


@triton.jit
def _mrope_fused_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_num_tokens,
    q_stride,
    k_stride,
    cache_stride,
    position_axis_stride,
    position_token_stride,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    tile = tl.program_id(0)
    offs_t = tile * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    mask_t = offs_t < q_num_tokens

    temporal_position = tl.load(
        positions_ptr + offs_t * position_token_stride, mask=mask_t, other=0
    ).to(tl.int32)
    height_position = tl.load(
        positions_ptr + position_axis_stride + offs_t * position_token_stride,
        mask=mask_t,
        other=0,
    ).to(tl.int32)
    width_position = tl.load(
        positions_ptr
        + 2 * position_axis_stride
        + offs_t * position_token_stride,
        mask=mask_t,
        other=0,
    ).to(tl.int32)

    pair = tl.arange(0, BLOCK_PAIRS)
    pair_mask = mask_t[:, None] & (pair[None, :] < HALF_ROTARY)
    position = tl.where(
        pair[None, :] < SECTION_T,
        temporal_position[:, None],
        tl.where(
            pair[None, :] < SECTION_T + SECTION_H,
            height_position[:, None],
            width_position[:, None],
        ),
    )
    cache_base = cos_sin_cache_ptr + position * cache_stride
    cos = tl.load(cache_base + pair[None, :], mask=pair_mask, other=0.0).to(
        tl.float32
    )
    sin = tl.load(
        cache_base + HALF_ROTARY + pair[None, :], mask=pair_mask, other=0.0
    ).to(tl.float32)
    cos3 = cos[:, None, :]
    sin3 = sin[:, None, :]

    # ---- q heads ----
    head_q = tl.arange(0, Q_HEADS)
    q_row = (
        offs_t[:, None, None] * q_stride + head_q[None, :, None] * HEAD_SIZE
    )
    first_q = tl.load(
        q_ptr + q_row + pair[None, None, :],
        mask=mask_t[:, None, None],
        other=0.0,
    ).to(tl.float32)
    second_q = tl.load(
        q_ptr + q_row + HALF_ROTARY + pair[None, None, :],
        mask=mask_t[:, None, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        q_out_ptr + q_row + pair[None, None, :],
        first_q * cos3 - second_q * sin3,
        mask=mask_t[:, None, None],
    )
    tl.store(
        q_out_ptr + q_row + HALF_ROTARY + pair[None, None, :],
        second_q * cos3 + first_q * sin3,
        mask=mask_t[:, None, None],
    )
    if HEAD_SIZE > ROTARY_DIM:
        tail = tl.arange(0, HEAD_SIZE - ROTARY_DIM)
        tail_off = q_row + ROTARY_DIM + tail[None, None, :]
        tail_q = tl.load(q_ptr + tail_off, mask=mask_t[:, None, None])
        tl.store(q_out_ptr + tail_off, tail_q, mask=mask_t[:, None, None])

    # ---- k heads ----
    head_k = tl.arange(0, K_HEADS)
    k_row = (
        offs_t[:, None, None] * k_stride + head_k[None, :, None] * HEAD_SIZE
    )
    first_k = tl.load(
        k_ptr + k_row + pair[None, None, :],
        mask=mask_t[:, None, None],
        other=0.0,
    ).to(tl.float32)
    second_k = tl.load(
        k_ptr + k_row + HALF_ROTARY + pair[None, None, :],
        mask=mask_t[:, None, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        k_out_ptr + k_row + pair[None, None, :],
        first_k * cos3 - second_k * sin3,
        mask=mask_t[:, None, None],
    )
    tl.store(
        k_out_ptr + k_row + HALF_ROTARY + pair[None, None, :],
        second_k * cos3 + first_k * sin3,
        mask=mask_t[:, None, None],
    )
    if HEAD_SIZE > ROTARY_DIM:
        tail = tl.arange(0, HEAD_SIZE - ROTARY_DIM)
        tail_off = k_row + ROTARY_DIM + tail[None, None, :]
        tail_k = tl.load(k_ptr + tail_off, mask=mask_t[:, None, None])
        tl.store(k_out_ptr + tail_off, tail_k, mask=mask_t[:, None, None])


def triton_mrope_fused(
    q,
    k,
    cos_sin_cache,
    positions,
    mrope_section,
    head_size,
    rotary_dim,
):
    q_num_tokens, q_width = q.shape
    k_num_tokens, k_width = k.shape
    num_heads_q = q_width // head_size
    num_heads_k = k_width // head_size
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)

    num_tokens = max(q_num_tokens, k_num_tokens)
    if num_tokens == 0:
        return q_out, k_out

    block_pairs = triton.next_power_of_2(rotary_dim // 2)
    grid = (triton.cdiv(num_tokens, BLOCK_TOKENS),)
    _mrope_fused_kernel[grid](
        q,
        k,
        q_out,
        k_out,
        cos_sin_cache,
        positions,
        q_num_tokens,
        q.stride(0),
        k.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        positions.stride(1),
        Q_HEADS=num_heads_q,
        K_HEADS=num_heads_k,
        HEAD_SIZE=head_size,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=rotary_dim // 2,
        BLOCK_PAIRS=block_pairs,
        SECTION_T=int(mrope_section[0]),
        SECTION_H=int(mrope_section[1]),
        BLOCK_TOKENS=BLOCK_TOKENS,
        num_warps=NUM_WARPS,
        **DISABLE_AUTO_BLOCKIFY,
    )
    return q_out, k_out


__all__ = ["triton_mrope_fused"]

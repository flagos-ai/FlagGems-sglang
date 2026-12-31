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

"""triton_mrope_fused — multimodal rotary position embedding for Q and K.

Rotates the first ``rotary_dim`` channels of every head of q and k in place
with the SGLang v0.5.18 M-RoPE interface. Every half-rotary pair selects its
position axis from temporal / height / width according to:

* contiguous sections (default),
* interleaved sections (``mrope_interleaved``),
* a per-pair axis map (``mrope_interleaved_glm`` + ``axis_map``),

and pairs channels either NeoX-style (``i`` with ``i + rotary_dim // 2``) or
adjacent even/odd lanes (``is_neox_style=False``). Channels beyond
``rotary_dim`` are never read or written, so partial-rotary tails and row
padding are preserved. Q and K are updated in place and ``None`` is returned.

Optimization strategy (v1, tuned for Ascend 910B4), extended for the full
SGLang M-RoPE contract:
    A single kernel launch covers both q and k: each program handles a tile of
    BLOCK_TOKENS tokens, loads the three axis positions once, builds the
    [tokens, pairs] cos/sin tables and applies the rotation to the q heads
    ([BLOCK_TOKENS, PAD_Q_HEADS, pairs]) and the k heads
    ([BLOCK_TOKENS, PAD_K_HEADS, pairs]) in the same program. Head counts are
    padded to powers of two with masks so non-power-of-two head counts work.
    BLOCK_TOKENS=16 with 8 warps fits the UB budget.
"""

import triton
import triton.language as tl

from flaggems_sglang.ops.triton_mrope_fused import (
    _validate_mrope_inputs,
)
from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY

BLOCK_TOKENS = 16
# The adjacent even/odd (non-NeoX) pairing keeps two strided offset vectors,
# which overflows the UB budget at BLOCK_TOKENS=16 on 910B4.
NON_NEOX_BLOCK_TOKENS = 8
NUM_WARPS = 8


@triton.jit
def _mrope_fused_kernel(
    q_ptr,
    k_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    axis_map_ptr,
    q_stride,
    k_stride,
    cache_stride,
    position_axis_stride,
    position_token_stride,
    num_tokens,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    PAD_Q_HEADS: tl.constexpr,
    PAD_K_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GLM: tl.constexpr,
    NEOX: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    tile = tl.program_id(0)
    offs_t = tile * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    mask_t = offs_t < num_tokens

    pos_off = offs_t * position_token_stride
    temporal_position = tl.load(
        positions_ptr + pos_off, mask=mask_t, other=0
    ).to(tl.int32)
    height_position = tl.load(
        positions_ptr + position_axis_stride + pos_off,
        mask=mask_t,
        other=0,
    ).to(tl.int32)
    width_position = tl.load(
        positions_ptr + 2 * position_axis_stride + pos_off,
        mask=mask_t,
        other=0,
    ).to(tl.int32)

    pair = tl.arange(0, BLOCK_PAIRS)
    pair_mask = pair < HALF_ROTARY

    if INTERLEAVED:
        if GLM:
            axis = tl.load(axis_map_ptr + pair, mask=pair_mask, other=0)
            axis_valid = (axis == 0) | (axis == 1) | (axis == 2)
            load_mask = pair_mask & axis_valid
        else:
            h_mask = pair_mask & ((pair % 3) == 1) & (pair <= 3 * SECTION_H)
            w_mask = pair_mask & ((pair % 3) == 2) & (pair <= 3 * SECTION_W)
            axis = tl.where(h_mask, 1, tl.where(w_mask, 2, 0))
            load_mask = pair_mask
    else:
        axis = tl.where(
            pair < SECTION_T,
            0,
            tl.where(pair < SECTION_T + SECTION_H, 1, 2),
        )
        load_mask = pair_mask

    position = tl.where(
        axis[None, :] == 0,
        temporal_position[:, None],
        tl.where(
            axis[None, :] == 1,
            height_position[:, None],
            width_position[:, None],
        ),
    )
    cache_base = cos_sin_cache_ptr + position * cache_stride
    cache_mask = mask_t[:, None] & load_mask[None, :]
    cos = tl.load(cache_base + pair[None, :], mask=cache_mask, other=0.0).to(
        tl.float32
    )
    sin = tl.load(
        cache_base + HALF_ROTARY + pair[None, :],
        mask=cache_mask,
        other=0.0,
    ).to(tl.float32)
    cos3 = cos[:, None, :]
    sin3 = sin[:, None, :]

    if NEOX:
        first_off = pair
        second_off = HALF_ROTARY + pair
    else:
        first_off = 2 * pair
        second_off = 2 * pair + 1

    lane_mask = mask_t[:, None] & pair_mask[None, :]

    # ---- q heads ----
    head_q = tl.arange(0, PAD_Q_HEADS)
    q_mask = lane_mask[:, None, :] & (head_q[None, :, None] < Q_HEADS)
    q_row = (
        offs_t[:, None, None] * q_stride + head_q[None, :, None] * HEAD_SIZE
    )
    q_first = tl.load(
        q_ptr + q_row + first_off[None, None, :],
        mask=q_mask,
        other=0.0,
    ).to(tl.float32)
    q_second = tl.load(
        q_ptr + q_row + second_off[None, None, :],
        mask=q_mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        q_ptr + q_row + first_off[None, None, :],
        q_first * cos3 - q_second * sin3,
        mask=q_mask,
    )
    tl.store(
        q_ptr + q_row + second_off[None, None, :],
        q_second * cos3 + q_first * sin3,
        mask=q_mask,
    )

    # ---- k heads ----
    head_k = tl.arange(0, PAD_K_HEADS)
    k_mask = lane_mask[:, None, :] & (head_k[None, :, None] < K_HEADS)
    k_row = (
        offs_t[:, None, None] * k_stride + head_k[None, :, None] * HEAD_SIZE
    )
    k_first = tl.load(
        k_ptr + k_row + first_off[None, None, :],
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    k_second = tl.load(
        k_ptr + k_row + second_off[None, None, :],
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        k_ptr + k_row + first_off[None, None, :],
        k_first * cos3 - k_second * sin3,
        mask=k_mask,
    )
    tl.store(
        k_ptr + k_row + second_off[None, None, :],
        k_second * cos3 + k_first * sin3,
        mask=k_mask,
    )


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
    num_heads_q = q.shape[1] // head_size
    num_heads_k = k.shape[1] // head_size
    if num_tokens == 0 or (num_heads_q == 0 and num_heads_k == 0):
        return None

    half_rotary = rotary_dim // 2
    block_pairs = max(1, triton.next_power_of_2(half_rotary))
    pad_q_heads = max(1, triton.next_power_of_2(num_heads_q))
    pad_k_heads = max(1, triton.next_power_of_2(num_heads_k))
    axis_map_ptr = positions if axis_map is None else axis_map
    block_tokens = (
        BLOCK_TOKENS if bool(is_neox_style) else NON_NEOX_BLOCK_TOKENS
    )
    grid = (triton.cdiv(num_tokens, block_tokens),)
    _mrope_fused_kernel[grid](
        q,
        k,
        cos_sin_cache,
        positions,
        axis_map_ptr,
        q.stride(0),
        k.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        positions.stride(1),
        num_tokens,
        Q_HEADS=num_heads_q,
        K_HEADS=num_heads_k,
        PAD_Q_HEADS=pad_q_heads,
        PAD_K_HEADS=pad_k_heads,
        HEAD_SIZE=head_size,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=half_rotary,
        BLOCK_PAIRS=block_pairs,
        SECTION_T=int(mrope_section[0]),
        SECTION_H=int(mrope_section[1]),
        SECTION_W=int(mrope_section[2]),
        INTERLEAVED=bool(mrope_interleaved),
        GLM=bool(mrope_interleaved_glm),
        NEOX=bool(is_neox_style),
        BLOCK_TOKENS=block_tokens,
        num_warps=NUM_WARPS,
        **DISABLE_AUTO_BLOCKIFY,
    )
    return None


__all__ = ["triton_mrope_fused"]

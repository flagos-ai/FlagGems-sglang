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

"""Kunlunxin triton_mrope_fused (SGLang v0.5.18 interface).

Rotates the first ``rotary_dim`` channels of every head of q and k in place;
channels past ``rotary_dim`` and row padding are untouched. Axis selection
covers contiguous sections, interleaved sections and GLM ``axis_map``; channel
pairing covers NeoX (rotate-half) and adjacent even/odd lanes. Returns None.
"""

import triton
import triton.language as tl

from flaggems_sglang.ops.triton_mrope_fused import (
    _validate_mrope_inputs,
)


@triton.jit
def _mrope_kernel(
    x_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    axis_map_ptr,
    input_stride,
    cache_stride,
    position_axis_stride,
    position_token_stride,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GLM: tl.constexpr,
    NEOX: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    token = tl.program_id(0)
    head_group = tl.program_id(1) * BLOCK_HEADS
    pair = tl.program_id(2)
    half_rotary: tl.constexpr = ROTARY_DIM // 2

    if INTERLEAVED:
        if GLM:
            axis = tl.load(axis_map_ptr + pair)
        else:
            h_mask = ((pair % 3) == 1) & (pair <= 3 * SECTION_H)
            w_mask = ((pair % 3) == 2) & (pair <= 3 * SECTION_W)
            axis = tl.where(h_mask, 1, tl.where(w_mask, 2, 0))
    else:
        axis = tl.where(
            pair < SECTION_T,
            0,
            tl.where(pair < SECTION_T + SECTION_H, 1, 2),
        )
    axis_valid = (axis == 0) | (axis == 1) | (axis == 2)

    pos_off = token * position_token_stride
    temporal_position = tl.load(positions_ptr + pos_off)
    height_position = tl.load(positions_ptr + position_axis_stride + pos_off)
    width_position = tl.load(
        positions_ptr + 2 * position_axis_stride + pos_off
    )
    position = tl.where(
        axis == 0,
        temporal_position,
        tl.where(axis == 1, height_position, width_position),
    )
    cache_base = cos_sin_cache_ptr + position * cache_stride
    cos = tl.load(cache_base + pair).to(tl.float32)
    sin = tl.load(cache_base + half_rotary + pair).to(tl.float32)
    cos = tl.where(axis_valid, cos, 0.0)
    sin = tl.where(axis_valid, sin, 0.0)

    if NEOX:
        first_off = pair
        second_off = half_rotary + pair
    else:
        first_off = 2 * pair
        second_off = 2 * pair + 1

    head = head_group + tl.arange(0, BLOCK_HEADS)
    head_mask = head < NUM_HEADS
    row_base = token * input_stride + head * HEAD_SIZE
    first = tl.load(
        x_ptr + row_base + first_off, mask=head_mask, other=0.0
    ).to(tl.float32)
    second = tl.load(
        x_ptr + row_base + second_off, mask=head_mask, other=0.0
    ).to(tl.float32)
    tl.store(
        x_ptr + row_base + first_off,
        first * cos - second * sin,
        mask=head_mask,
    )
    tl.store(
        x_ptr + row_base + second_off,
        second * cos + first * sin,
        mask=head_mask,
    )


def _apply_mrope(
    x,
    cos_sin_cache,
    positions,
    axis_map_ptr,
    mrope_section,
    head_size,
    rotary_dim,
    mrope_interleaved,
    mrope_interleaved_glm,
    is_neox_style,
):
    num_tokens, width = x.shape
    num_heads = width // head_size
    if num_heads == 0:
        return
    block_heads = 8
    half_rotary = rotary_dim // 2
    head_groups = triton.cdiv(num_heads, block_heads)
    grid = (num_tokens, head_groups, half_rotary)
    _mrope_kernel[grid](
        x,
        cos_sin_cache,
        positions,
        axis_map_ptr,
        x.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        positions.stride(1),
        NUM_HEADS=num_heads,
        HEAD_SIZE=head_size,
        ROTARY_DIM=rotary_dim,
        SECTION_T=int(mrope_section[0]),
        SECTION_H=int(mrope_section[1]),
        SECTION_W=int(mrope_section[2]),
        INTERLEAVED=bool(mrope_interleaved),
        GLM=bool(mrope_interleaved_glm),
        NEOX=bool(is_neox_style),
        BLOCK_HEADS=block_heads,
        num_warps=1,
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
    if q.shape[0] == 0:
        return None
    axis_map_ptr = positions if axis_map is None else axis_map
    _apply_mrope(
        q,
        cos_sin_cache,
        positions,
        axis_map_ptr,
        mrope_section,
        head_size,
        rotary_dim,
        mrope_interleaved,
        mrope_interleaved_glm,
        is_neox_style,
    )
    _apply_mrope(
        k,
        cos_sin_cache,
        positions,
        axis_map_ptr,
        mrope_section,
        head_size,
        rotary_dim,
        mrope_interleaved,
        mrope_interleaved_glm,
        is_neox_style,
    )
    return None


__all__ = ["triton_mrope_fused"]

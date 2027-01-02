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

"""Fused multimodal RoPE for Q and K (SGLang v0.5.18 interface).

The public callable mirrors
``sglang.kernels.ops.attention.rotary_triton.triton_mrope_fused``:

    q:  [T, n_qh * head_size]
    k:  [T, n_kh * head_size]
    cos_sin_cache: [max_pos, rotary_dim]
    positions: [3, T] int64/int32 (temporal, height, width)
    mrope_section: [section_t, section_h, section_w]
    head_size: channels per head
    rotary_dim: rotated channels per head (<= head_size)
    mrope_interleaved: strided (T/H/W by %3) axis selection
    mrope_interleaved_glm: per-pair axis selection from ``axis_map``
    is_neox_style: rotate (i, i + rd/2) instead of (2i, 2i + 1)
    axis_map: [rotary_dim // 2] int32, required for GLM interleaved

Q and K are rotated in place and ``None`` is returned. Only the first
``rotary_dim`` channels of each head are read/written; the remaining channels
and any row padding are preserved. All strides are taken from the tensors, so
row-padded views and ``positions[:, :N]`` slices are supported.
"""

import torch
import triton
import triton.language as tl


def _validate_mrope_inputs(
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
):
    """Shared argument checks for the generic and vendor implementations."""
    if not isinstance(q, torch.Tensor) or not isinstance(k, torch.Tensor):
        raise TypeError("q and k must be torch.Tensor")
    if q.ndim != 2 or k.ndim != 2:
        raise ValueError("q and k must be 2D (num_tokens, heads * head_size)")
    if q.shape[0] != k.shape[0]:
        raise ValueError("q and k must have the same number of tokens")
    if head_size <= 0 or rotary_dim <= 0:
        raise ValueError("head_size and rotary_dim must be positive")
    if rotary_dim > head_size:
        raise ValueError("rotary_dim must not exceed head_size")
    if rotary_dim % 2 != 0:
        raise ValueError("rotary_dim must be even")
    if q.shape[1] % head_size != 0:
        raise ValueError("q width must be a multiple of head_size")
    if k.shape[1] % head_size != 0:
        raise ValueError("k width must be a multiple of head_size")
    if not isinstance(positions, torch.Tensor) or positions.ndim != 2:
        raise ValueError("positions must be a 2D tensor (3, num_tokens)")
    if positions.shape[0] != 3:
        raise ValueError("positions must have 3 rows (T, H, W)")
    if positions.shape[1] != q.shape[0]:
        raise ValueError("positions must have one column per token")
    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be int32 or int64")
    if not isinstance(cos_sin_cache, torch.Tensor):
        raise TypeError("cos_sin_cache must be torch.Tensor")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rotary_dim:
        raise ValueError("cos_sin_cache must be (max_position, rotary_dim)")
    if len(mrope_section) != 3:
        raise ValueError("mrope_section must have three entries")
    if q.stride(1) != 1 or k.stride(1) != 1:
        raise ValueError("q and k must be contiguous along the last dimension")
    if cos_sin_cache.stride(1) != 1:
        raise ValueError("cos_sin_cache must be contiguous along the last dim")
    if mrope_interleaved_glm:
        if axis_map is None:
            raise ValueError(
                "axis_map is required when mrope_interleaved_glm is set"
            )
        if not isinstance(axis_map, torch.Tensor):
            raise TypeError("axis_map must be a torch.Tensor")
        if axis_map.numel() < rotary_dim // 2:
            raise ValueError("axis_map must hold rotary_dim // 2 axis entries")
        if axis_map.stride(-1) != 1:
            raise ValueError(
                "axis_map must be contiguous along the last dimension"
            )
    for name, tensor in (
        ("k", k),
        ("cos_sin_cache", cos_sin_cache),
        ("positions", positions),
    ):
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
    if axis_map is not None and isinstance(axis_map, torch.Tensor):
        if axis_map.device != q.device:
            raise ValueError("axis_map must be on the same device as q")


@triton.jit
def _mrope_qk_kernel(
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
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GLM: tl.constexpr,
    NEOX: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
):
    token = tl.program_id(0)
    half_rotary: tl.constexpr = ROTARY_DIM // 2

    pos_off = token * position_token_stride
    temporal_position = tl.load(positions_ptr + pos_off)
    height_position = tl.load(positions_ptr + position_axis_stride + pos_off)
    width_position = tl.load(
        positions_ptr + 2 * position_axis_stride + pos_off
    )

    pair = tl.arange(0, BLOCK_PAIRS)
    pair_mask = pair < half_rotary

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
        axis == 0,
        temporal_position,
        tl.where(axis == 1, height_position, width_position),
    )
    cache_base = cos_sin_cache_ptr + position * cache_stride
    cos = tl.load(cache_base + pair, mask=load_mask, other=0.0).to(tl.float32)
    sin = tl.load(
        cache_base + half_rotary + pair, mask=load_mask, other=0.0
    ).to(tl.float32)

    head = tl.arange(0, BLOCK_HEADS)
    if NEOX:
        first_off = pair
        second_off = half_rotary + pair
    else:
        first_off = 2 * pair
        second_off = 2 * pair + 1

    # Rotate q in place.
    q_mask = (head[:, None] < NUM_Q_HEADS) & pair_mask[None, :]
    q_row = token * q_stride + head[:, None] * HEAD_SIZE
    q_first = tl.load(
        q_ptr + q_row + first_off[None, :], mask=q_mask, other=0.0
    ).to(tl.float32)
    q_second = tl.load(
        q_ptr + q_row + second_off[None, :], mask=q_mask, other=0.0
    ).to(tl.float32)
    tl.store(
        q_ptr + q_row + first_off[None, :],
        q_first * cos[None, :] - q_second * sin[None, :],
        mask=q_mask,
    )
    tl.store(
        q_ptr + q_row + second_off[None, :],
        q_second * cos[None, :] + q_first * sin[None, :],
        mask=q_mask,
    )

    # Rotate k in place.
    k_mask = (head[:, None] < NUM_K_HEADS) & pair_mask[None, :]
    k_row = token * k_stride + head[:, None] * HEAD_SIZE
    k_first = tl.load(
        k_ptr + k_row + first_off[None, :], mask=k_mask, other=0.0
    ).to(tl.float32)
    k_second = tl.load(
        k_ptr + k_row + second_off[None, :], mask=k_mask, other=0.0
    ).to(tl.float32)
    tl.store(
        k_ptr + k_row + first_off[None, :],
        k_first * cos[None, :] - k_second * sin[None, :],
        mask=k_mask,
    )
    tl.store(
        k_ptr + k_row + second_off[None, :],
        k_second * cos[None, :] + k_first * sin[None, :],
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
    num_q_heads = q.shape[1] // head_size
    num_k_heads = k.shape[1] // head_size
    if num_tokens == 0 or (num_q_heads == 0 and num_k_heads == 0):
        return None

    block_heads = max(1, triton.next_power_of_2(max(num_q_heads, num_k_heads)))
    block_pairs = max(1, triton.next_power_of_2(rotary_dim // 2))
    if axis_map is None:
        # Unused by the kernel unless GLM interleaved is enabled; some
        # vendors reject a null pointer argument even on dead branches.
        axis_map_ptr = positions
    else:
        axis_map_ptr = axis_map

    _mrope_qk_kernel[(num_tokens,)](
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
        NUM_Q_HEADS=num_q_heads,
        NUM_K_HEADS=num_k_heads,
        HEAD_SIZE=head_size,
        ROTARY_DIM=rotary_dim,
        SECTION_T=int(mrope_section[0]),
        SECTION_H=int(mrope_section[1]),
        SECTION_W=int(mrope_section[2]),
        INTERLEAVED=bool(mrope_interleaved),
        GLM=bool(mrope_interleaved_glm),
        NEOX=bool(is_neox_style),
        BLOCK_HEADS=block_heads,
        BLOCK_PAIRS=block_pairs,
        num_warps=4,
    )
    return None


__all__ = ["triton_mrope_fused"]

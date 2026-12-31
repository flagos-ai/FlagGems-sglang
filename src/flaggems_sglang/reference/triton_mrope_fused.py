# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-torch reference implementation of triton_mrope_fused.

Mirrors the SGLang v0.5.18 ``triton_mrope_fused`` contract: axis selection
supports contiguous sections, interleaved sections, and GLM axis maps;
rotation supports both NeoX (rotate-half) and adjacent even/odd pairing; Q and
K are updated in place and ``None`` is returned. Only the first ``rotary_dim``
channels of each head are written, so partial-rotary tails and row padding are
preserved.
"""

import torch


def _row(cos_sin_cache, positions_axis):
    return cos_sin_cache[positions_axis.long()]


def _apply_rope_inplace(x, cos, sin, head_size, rotary_dim, is_neox_style):
    num_tokens = x.shape[0]
    num_heads = x.shape[1] // head_size
    half_rd = rotary_dim // 2
    # view() keeps row-padded 2D views backed by the original storage.
    x_view = x.view(num_tokens, num_heads, head_size)
    rot = x_view[..., :rotary_dim].float().clone()
    cos_e = cos[:, None, :]
    sin_e = sin[:, None, :]
    if is_neox_style:
        x1 = rot[..., :half_rd]
        x2 = rot[..., half_rd:rotary_dim]
        new1 = x1 * cos_e - x2 * sin_e
        new2 = x2 * cos_e + x1 * sin_e
        out = torch.cat([new1, new2], dim=-1)
    else:
        pairs = rot.reshape(num_tokens, num_heads, half_rd, 2)
        x1 = pairs[..., 0]
        x2 = pairs[..., 1]
        new1 = x1 * cos_e - x2 * sin_e
        new2 = x2 * cos_e + x1 * sin_e
        out = torch.stack([new1, new2], dim=-1)
        out = out.reshape(num_tokens, num_heads, rotary_dim)
    x_view[..., :rotary_dim] = out.to(x.dtype)


def reference(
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
    """In-place pure-torch triton_mrope_fused.

    Args:
        q: Tensor[T, n_qh * head_size]
        k: Tensor[T, n_kh * head_size]
        cos_sin_cache: Tensor[max_pos, rotary_dim]
        positions: Tensor[3, T] int64/int32
        mrope_section: list[int, int, int]
        head_size: int
        rotary_dim: int
        mrope_interleaved: bool
        mrope_interleaved_glm: bool
        is_neox_style: bool
        axis_map: optional Tensor[rotary_dim // 2] int32

    Returns:
        None. ``q`` and ``k`` are rotated in place.
    """
    num_tokens = q.shape[0]
    if num_tokens == 0:
        return None
    half_rd = rotary_dim // 2
    device = q.device
    idx = torch.arange(half_rd, device=device)

    if mrope_interleaved:
        if mrope_interleaved_glm:
            if axis_map is None:
                raise ValueError(
                    "axis_map is required when mrope_interleaved_glm is set"
                )
            axes = axis_map.reshape(-1)[:half_rd].long()
            t_mask = axes == 0
            h_mask = axes == 1
            w_mask = axes == 2
        else:
            sec_t, sec_h, sec_w = (int(v) for v in mrope_section)
            h_mask = ((idx % 3) == 1) & (idx <= 3 * sec_h)
            w_mask = ((idx % 3) == 2) & (idx <= 3 * sec_w)
            t_mask = ~(h_mask | w_mask)
    else:
        sec_t, sec_h, _ = (int(v) for v in mrope_section)
        t_mask = idx < sec_t
        h_mask = (idx >= sec_t) & (idx < sec_t + sec_h)
        w_mask = idx >= sec_t + sec_h

    t_row = _row(cos_sin_cache, positions[0])
    h_row = _row(cos_sin_cache, positions[1])
    w_row = _row(cos_sin_cache, positions[2])
    t_cos = t_row[:, :half_rd].float()
    h_cos = h_row[:, :half_rd].float()
    w_cos = w_row[:, :half_rd].float()
    t_sin = t_row[:, half_rd:rotary_dim].float()
    h_sin = h_row[:, half_rd:rotary_dim].float()
    w_sin = w_row[:, half_rd:rotary_dim].float()
    zeros = torch.zeros(
        (num_tokens, half_rd), dtype=torch.float32, device=device
    )
    cos = (
        torch.where(t_mask, t_cos, zeros)
        + torch.where(h_mask, h_cos, zeros)
        + torch.where(w_mask, w_cos, zeros)
    )
    sin = (
        torch.where(t_mask, t_sin, zeros)
        + torch.where(h_mask, h_sin, zeros)
        + torch.where(w_mask, w_sin, zeros)
    )

    _apply_rope_inplace(q, cos, sin, head_size, rotary_dim, is_neox_style)
    _apply_rope_inplace(k, cos, sin, head_size, rotary_dim, is_neox_style)
    return None

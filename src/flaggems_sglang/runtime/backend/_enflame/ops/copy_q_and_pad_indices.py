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

"""Copy strided queries and pad index rows on Enflame GCU."""

import torch
import triton
import triton.language as tl

__all__ = ["copy_q_and_pad_indices"]

_MAX_GRID_X = 65535


def can_copy_q_and_pad_indices(
    q: torch.Tensor,
    indices: torch.Tensor,
    padded_width: int,
) -> bool:
    return bool(
        q.device.type not in ("cpu", "meta")
        and q.device == indices.device
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.stride(2) == 1
        and indices.dtype == torch.int32
        and indices.ndim == 2
        and indices.stride(1) == 1
        and q.shape[0] == indices.shape[0]
        and q.shape[1] > 0
        and q.shape[2] > 0
        and indices.shape[1] > 0
        and padded_width > indices.shape[1]
    )


# Fold the row and column tiles into a clamped 1D grid-stride launch so large
# row counts stay below the grid.x hardware limit of 65535.
@triton.jit
def _copy_q_and_pad_indices_kernel(
    q_ptr,
    q_out_ptr,
    indices_ptr,
    indices_out_ptr,
    num_rows,
    q_stride_0,
    q_stride_1,
    indices_stride_0,
    num_tiles_total,
    tiles_per_row,
    Q_ROW_ELEMS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOGICAL_WIDTH: tl.constexpr,
    PADDED_WIDTH: tl.constexpr,
    HAS_Q_COPY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile_id in tl.range(pid, num_tiles_total, num_progs):
        row = (tile_id // tiles_per_row).to(tl.int64)
        col_tile = tile_id - (tile_id // tiles_per_row) * tiles_per_row
        cols = col_tile * BLOCK + tl.arange(0, BLOCK)

        if HAS_Q_COPY:
            q_mask = cols < Q_ROW_ELEMS
            head = cols // HEAD_DIM
            dim = cols % HEAD_DIM
            q_value = tl.load(
                q_ptr
                + row * q_stride_0
                + head.to(tl.int64) * q_stride_1
                + dim.to(tl.int64),
                mask=q_mask,
            )
            tl.store(
                q_out_ptr + row * Q_ROW_ELEMS + cols, q_value, mask=q_mask
            )

        indices_mask = cols < PADDED_WIDTH
        indices_value = tl.load(
            indices_ptr + row * indices_stride_0 + cols,
            mask=cols < LOGICAL_WIDTH,
            other=-1,
        )
        tl.store(
            indices_out_ptr + row * PADDED_WIDTH + cols,
            indices_value,
            mask=indices_mask,
        )


def copy_q_and_pad_indices(
    q: torch.Tensor,
    indices: torch.Tensor,
    padded_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous queries and pad the index rows with -1."""
    if not can_copy_q_and_pad_indices(q, indices, padded_width):
        raise ValueError(
            "unsupported Q/indices layout for fused decode-input copy"
        )

    num_rows, num_heads, head_dim = q.shape
    q_out = (
        q
        if q.is_contiguous()
        else torch.empty(
            q.shape,
            dtype=q.dtype,
            device=q.device,
        )
    )
    indices_out = torch.empty(
        (num_rows, padded_width),
        dtype=indices.dtype,
        device=indices.device,
    )
    if num_rows == 0:
        return q_out, indices_out

    q_row_elems = num_heads * head_dim
    has_q_copy = not q.is_contiguous()
    block = 512
    if has_q_copy:
        num_warps = 4 if q_row_elems <= 2048 else 8
    else:
        num_warps = 2
    row_width = max(q_row_elems if has_q_copy else 0, padded_width)
    tiles_per_row = triton.cdiv(row_width, block)
    num_tiles_total = num_rows * tiles_per_row
    grid = (min(num_tiles_total, _MAX_GRID_X),)
    _copy_q_and_pad_indices_kernel[grid](
        q,
        q_out,
        indices,
        indices_out,
        num_rows,
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        num_tiles_total,
        tiles_per_row,
        Q_ROW_ELEMS=q_row_elems,
        HEAD_DIM=head_dim,
        LOGICAL_WIDTH=indices.shape[1],
        PADDED_WIDTH=padded_width,
        HAS_Q_COPY=has_q_copy,
        BLOCK=block,
        num_warps=num_warps,
    )
    return q_out, indices_out

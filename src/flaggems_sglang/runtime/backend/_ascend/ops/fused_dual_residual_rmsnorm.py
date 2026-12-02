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

"""Single-pass dual residual RMSNorm implemented in portable Triton."""

import torch
import triton
import triton.language as tl

__all__ = ["fused_dual_residual_rmsnorm"]


@triton.jit
def _fused_dual_residual_rmsnorm_kernel(
    x_ptr,
    residual_ptr,
    weight1_ptr,
    weight2_ptr,
    output_ptr,
    mid_ptr,
    stride_x,
    stride_residual,
    stride_output,
    stride_mid,
    hidden: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < hidden
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    rms1 = tl.sqrt(tl.sum(x * x, axis=0) * (1.0 / hidden) + eps)
    weight1 = tl.load(weight1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normalized1 = ((x / rms1) * weight1).to(residual_ptr.dtype.element_ty)
    residual = tl.load(
        residual_ptr + row * stride_residual + cols, mask=mask, other=0.0
    )
    mid = (residual + normalized1).to(residual_ptr.dtype.element_ty)
    tl.store(mid_ptr + row * stride_mid + cols, mid, mask=mask)
    mid32 = mid.to(tl.float32)
    rms2 = tl.sqrt(tl.sum(mid32 * mid32, axis=0) * (1.0 / hidden) + eps)
    weight2 = tl.load(weight2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        output_ptr + row * stride_output + cols,
        (mid32 / rms2) * weight2,
        mask=mask,
    )


@triton.jit
def _fused_dual_residual_rmsnorm_rows_kernel(
    x_ptr,
    residual_ptr,
    weight1_ptr,
    weight2_ptr,
    output_ptr,
    mid_ptr,
    stride_x,
    stride_residual,
    stride_output,
    stride_mid,
    n_rows,
    hidden: tl.constexpr,
    eps,
    ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Multi-row tile variant: each program normalizes ROWS consecutive rows.

    One-row-per-program launches burn the budget on CTA dispatch once the
    grid grows past a few thousand CTAs (0.69x the reference at [4096,
    1024]).  Re-batching rows into one tile cuts the launch count by ROWS
    and loads both weight vectors once per program instead of once per
    row.  ROWS is chosen so ROWS * BLOCK_SIZE stays <= 8192 lanes (Ascend
    UB capacity).
    """
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    col_mask = cols < hidden
    weight1 = tl.load(weight1_ptr + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )
    weight2 = tl.load(weight2_ptr + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )
    rows = pid * ROWS + tl.arange(0, ROWS)
    tile_mask = (rows < n_rows)[:, None] & col_mask[None, :]
    offsets = rows[:, None] * stride_x + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=tile_mask, other=0.0).to(tl.float32)
    rms1 = tl.sqrt(tl.sum(x * x, axis=1) * (1.0 / hidden) + eps)
    normalized1 = ((x / rms1[:, None]) * weight1[None, :]).to(
        residual_ptr.dtype.element_ty
    )
    residual = tl.load(
        residual_ptr + rows[:, None] * stride_residual + cols[None, :],
        mask=tile_mask,
        other=0.0,
    )
    mid = (residual + normalized1).to(residual_ptr.dtype.element_ty)
    tl.store(
        mid_ptr + rows[:, None] * stride_mid + cols[None, :],
        mid,
        mask=tile_mask,
    )

    # The reference rounds the first normalized value before adding residual,
    # then rounds the sum again to residual.dtype. Preserve both boundaries.
    mid32 = mid.to(tl.float32)
    rms2 = tl.sqrt(tl.sum(mid32 * mid32, axis=1) * (1.0 / hidden) + eps)
    tl.store(
        output_ptr + rows[:, None] * stride_output + cols[None, :],
        (mid32 / rms2[:, None]) * weight2[None, :],
        mask=tile_mask,
    )


def fused_dual_residual_rmsnorm(x, residual, weight1, weight2, eps):
    batch, hidden = x.shape
    block_size = triton.next_power_of_2(hidden)
    # Single allocation for both outputs: each torch factory call costs
    # ~25-30us of host time inside timing loops on this backend, and
    # output/mid share shape and dtype. mid is an offset view of the same
    # buffer.
    outputs = torch.empty((2 * batch, hidden), device=x.device, dtype=x.dtype)
    output, mid = outputs[:batch], outputs[batch:]
    # Many narrow rows: re-batch rows per program where CTA dispatch
    # dominates (measured on 910B4: [4096, 1024] 303us -> 42us at ROWS=8;
    # [512, 1024] 37us -> 10us).  For wide rows the one-row kernel already
    # fills the tile, and ROWS=2 at hidden=4096 only wins on very large
    # batches ([4096, 4096] 300us -> 156us; it regressed at [512, 4096]).
    # Tiles stay <= 8192 lanes.
    if batch >= 64 and hidden <= 1024:
        _fused_dual_residual_rmsnorm_rows_kernel[(triton.cdiv(batch, 8),)](
            x,
            residual,
            weight1,
            weight2,
            output,
            mid,
            x.stride(0),
            residual.stride(0),
            output.stride(0),
            mid.stride(0),
            batch,
            hidden=hidden,
            eps=eps,
            ROWS=8,
            BLOCK_SIZE=block_size,
            num_warps=16,
            num_stages=1,
        )
        return output, mid
    if batch >= 2048 and hidden <= 4096:
        _fused_dual_residual_rmsnorm_rows_kernel[(triton.cdiv(batch, 2),)](
            x,
            residual,
            weight1,
            weight2,
            output,
            mid,
            x.stride(0),
            residual.stride(0),
            output.stride(0),
            mid.stride(0),
            batch,
            hidden=hidden,
            eps=eps,
            ROWS=2,
            BLOCK_SIZE=block_size,
            num_warps=16,
            num_stages=1,
        )
        return output, mid
    _fused_dual_residual_rmsnorm_kernel[(batch,)](
        x,
        residual,
        weight1,
        weight2,
        output,
        mid,
        x.stride(0),
        residual.stride(0),
        output.stride(0),
        mid.stride(0),
        hidden=hidden,
        eps=eps,
        BLOCK_SIZE=block_size,
        num_warps=4 if block_size <= 2048 else 8,
        num_stages=1,
    )
    return output, mid

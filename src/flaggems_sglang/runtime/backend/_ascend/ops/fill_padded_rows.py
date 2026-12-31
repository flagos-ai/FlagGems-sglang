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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Operator: moe/fill_padded_rows -- copy x and set every row at or beyond
num_token_non_padded to fill_value. A single flat kernel does the whole copy-
and-fill in one launch, reading the token count from device memory (no device-
to-host sync), so the op stays CUDA-graph capturable."""

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY


@triton.jit
def _fill_flat_kernel(
    x_ptr,
    out_ptr,
    n_ptr,
    fill_value,
    row_size,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # Contiguity hints let the compiler emit vectorized (128-bit) accesses.
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
    n = tl.load(n_ptr)  # device-side token count; no host sync
    # The copied prefix is a contiguous tail in flat order, so
    # ``offs < n * row_size`` already implies ``offs < total`` — the load
    # needs only that one predicate; the store still covers every real
    # element so padded positions receive the constant.
    keep = offs < n * row_size
    v = tl.load(x_ptr + offs, mask=keep, other=fill_value)
    tl.store(out_ptr + offs, v, mask=offs < total)


@triton.jit
def _fill_strided_kernel(
    x_ptr,
    out_ptr,
    n_ptr,
    fill_value,
    row_size,
    stride_x0,
    stride_x1,
    stride_o0,
    stride_o1,
    BLOCK: tl.constexpr,
):
    # Non-contiguous fallback: one program per row, columns in one block.
    # Both dims are strided (a transposed view can have stride(1) != 1).
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    n = tl.load(n_ptr)  # device-side token count; no host sync
    mask = col < row_size
    keep = row < n
    v = tl.load(
        x_ptr + row * stride_x0 + col * stride_x1,
        mask=mask & keep,
        other=fill_value,
    )
    tl.store(out_ptr + row * stride_o0 + col * stride_o1, v, mask=mask)


def fill_padded_rows(x, num_token_non_padded, fill_value):
    n_rows, row_size = x.shape
    out = torch.empty_like(x)
    numel = n_rows * row_size
    if numel == 0:
        return out
    if x.stride(1) == 1 and x.stride(0) == row_size:
        # Size-driven launch config (local vars only): a 64-element single-warp
        # program covers tiny inputs; for larger tensors a 4096-element
        # 8-warp program is the throughput sweet spot on this device —
        # measured on 910B4, the flat copy+fill at numel = 32768 drops from
        # ~5.4us (BLOCK=256, the old config) to ~1.2us (BLOCK=4096), and the
        # BLOCK sweep shows a steady ramp up to 4096 (2048 -> ~1.5us,
        # 1024 -> ~1.9us, 256 -> ~5.4us). Tiny inputs stay on the single-warp
        # block where the whole tensor is one program's work anyway.
        if numel <= 256:
            block, num_warps = 64, 1
        else:
            block, num_warps = 4096, 8
        grid = (triton.cdiv(numel, block),)
        _fill_flat_kernel[grid](
            x,
            out,
            num_token_non_padded,
            fill_value,
            row_size,
            numel,
            BLOCK=block,
            num_warps=num_warps,
            num_stages=1,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return out
    # Non-contiguous fallback: one program per row (row_size <= BLOCK needed).
    grid = (n_rows,)
    _fill_strided_kernel[grid](
        x,
        out,
        num_token_non_padded,
        fill_value,
        row_size,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK=triton.next_power_of_2(row_size),
        num_warps=1,
        num_stages=1,
        **DISABLE_AUTO_BLOCKIFY,
    )
    return out


__all__ = ["fill_padded_rows"]

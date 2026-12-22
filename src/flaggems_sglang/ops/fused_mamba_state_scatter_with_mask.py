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

"""MTP state commit, ported from SGLang's mamba_state_scatter_triton.py."""

import math

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime import torch_device_fn


@triton.jit
def _fused_mamba_state_scatter_with_mask_kernel(
    src_ptr,
    dst_ptr,
    dst_indices_ptr,
    step_indices_ptr,
    elem_per_entry: tl.constexpr,
    src_layer_stride,
    src_req_stride,
    src_step_stride,
    dst_layer_stride,
    dst_req_stride,
    src_req_size,
    src_step_size,
    dst_req_size,
    BLOCK_SIZE: tl.constexpr,
):
    # Neighboring programs copy neighboring chunks of one state entry.
    pid_block = tl.program_id(0).to(tl.int64)
    pid_req = tl.program_id(1).to(tl.int64)
    pid_layer = tl.program_id(2).to(tl.int64)
    step = tl.load(step_indices_ptr + pid_req).to(tl.int64)
    dst_idx = tl.load(dst_indices_ptr + pid_req).to(tl.int64)
    valid = (
        (step >= 0)
        & (step < src_step_size)
        & (pid_req < src_req_size)
        & (dst_idx >= 0)
        & (dst_idx < dst_req_size)
    )
    if valid:
        src_offset = (
            pid_layer * src_layer_stride
            + pid_req * src_req_stride
            + step * src_step_stride
        )
        dst_offset = pid_layer * dst_layer_stride + dst_idx * dst_req_stride
        offsets = pid_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < elem_per_entry
        data = tl.load(src_ptr + src_offset + offsets, mask=mask, other=0)
        tl.store(dst_ptr + dst_offset + offsets, data, mask=mask)


def fused_mamba_state_scatter_with_mask(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
) -> None:
    """Commit accepted draft states to ``dst`` in place; return ``None``.

    ``dst`` has shape [layers, cache, *state], ``src`` has shape
    [layers, requests, draft_tokens, *state]. For every valid request i,
    dst[:, dst_indices_raw[i]] = src[:, i, step_indices_raw[i]].
    Negative steps and out-of-range destination, request or step indices
    are skipped. Untouched cache slots retain their previous values.

    State tensors must be contiguous and on the same accelerator as the
    1-D int32/int64 index arrays. Index arrays may be strided. Active
    destination indices must be unique within a call, as in SGLang's
    request pool; conflicting writes have no defined ordering. Source and
    destination storage must not overlap. Different state dtypes use the
    usual store conversion to dst.dtype.
    """
    if dst.ndim < 2 or src.ndim < 3:
        raise ValueError("dst must have rank >= 2 and src rank >= 3")
    if dst.shape[0] != src.shape[0]:
        raise ValueError("Layer dimension mismatch")
    if dst.shape[2:] != src.shape[3:]:
        raise ValueError("Trailing state dimensions mismatch")
    if dst_indices_raw.ndim != 1 or step_indices_raw.ndim != 1:
        raise ValueError("indices must be 1D")
    if dst_indices_raw.numel() != step_indices_raw.numel():
        raise ValueError("indices length mismatch")
    tensors = (dst, src, dst_indices_raw, step_indices_raw)
    if any(t.device != dst.device for t in tensors):
        raise ValueError("all tensors must be on the same device")
    if dst.device.type == "cpu":
        raise ValueError("state scatter requires accelerator tensors")
    if not dst.is_contiguous() or not src.is_contiguous():
        raise ValueError("dst and src tensors must be contiguous")
    if any(
        t.dtype not in (torch.int32, torch.int64)
        for t in (dst_indices_raw, step_indices_raw)
    ):
        raise ValueError("indices must have dtype int32 or int64")

    requests = step_indices_raw.numel()
    if requests == 0 or dst.numel() == 0 or src.numel() == 0:
        return
    # Keep int64 values intact: narrowing could wrap invalid indices into
    # valid cache slots. All address products in the kernel are also int64.
    dst_indices = dst_indices_raw.contiguous()
    step_indices = step_indices_raw.contiguous()
    elem_per_entry = math.prod(dst.shape[2:])
    block_size = 1024
    grid = (
        triton.cdiv(elem_per_entry, block_size),
        requests,
        dst.shape[0],
    )
    with torch_device_fn.device(dst.device):
        _fused_mamba_state_scatter_with_mask_kernel[grid](
            src,
            dst,
            dst_indices,
            step_indices,
            elem_per_entry,
            src.stride(0),
            src.stride(1),
            src.stride(2),
            dst.stride(0),
            dst.stride(1),
            src.shape[1],
            src.shape[2],
            dst.shape[1],
            BLOCK_SIZE=block_size,
        )


__all__ = ["fused_mamba_state_scatter_with_mask"]

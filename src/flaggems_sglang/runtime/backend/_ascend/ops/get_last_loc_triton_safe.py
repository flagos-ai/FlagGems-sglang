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

"""Ascend v0/v1/v2 implementations of last-token location lookup."""

import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _load_metadata_dsa(
    metadata_ptr, request_offsets, num_requests, BLOCK_SIZE: tl.constexpr
):
    metadata_buffer = tle.dsa.alloc(
        [BLOCK_SIZE], metadata_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    valid_count = tl.minimum(
        num_requests - tl.program_id(0) * BLOCK_SIZE, BLOCK_SIZE
    )
    tle.dsa.copy(
        metadata_ptr + request_offsets, metadata_buffer, [valid_count]
    )
    return tl.where(
        request_offsets < num_requests, tle.dsa.to_tensor(metadata_buffer), 0
    )


@triton.jit(do_not_specialize=["num_requests", "row_stride"])
def _last_loc_kernel(
    req_to_token_ptr,
    request_indices_ptr,
    prefix_lengths_ptr,
    output_ptr,
    num_requests,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
    USE_DSA: tl.constexpr,
    NARROW_ADDRESS: tl.constexpr,
):
    request_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active_requests = request_offsets < num_requests
    if USE_DSA:
        request_indices = _load_metadata_dsa(
            request_indices_ptr, request_offsets, num_requests, BLOCK_SIZE
        )
        prefix_lengths = _load_metadata_dsa(
            prefix_lengths_ptr, request_offsets, num_requests, BLOCK_SIZE
        )
    else:
        request_indices = tl.load(
            request_indices_ptr + request_offsets, active_requests, other=0
        )
        prefix_lengths = tl.load(
            prefix_lengths_ptr + request_offsets, active_requests, other=0
        )
    valid_prefix = active_requests & (prefix_lengths > 0)
    if NARROW_ADDRESS:
        token_offsets = (
            request_indices.to(tl.int32) * row_stride
            + prefix_lengths.to(tl.int32)
            - 1
        )
    else:
        token_offsets = (
            request_indices.to(tl.int64) * row_stride
            + prefix_lengths.to(tl.int64)
            - 1
        )
    token_offsets = tl.where(valid_prefix, token_offsets, 0)
    token_locations = tl.load(
        req_to_token_ptr + token_offsets, valid_prefix, other=-1
    )
    tl.store(output_ptr + request_offsets, token_locations, active_requests)


def get_last_loc_triton_safe(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    """Return the last prefix token location, or -1 for nonpositive prefixes."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v0")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    num_requests = prefix_lens_tensor.numel()
    output = torch.empty_like(prefix_lens_tensor)
    if num_requests == 0:
        return output
    row_stride = req_to_token.stride(0)
    block_size = 32 if num_requests <= 1024 else 128
    narrow_address = (
        version == "v2" and req_to_token.shape[0] * row_stride < 2**31
    )
    _last_loc_kernel[(triton.cdiv(num_requests, block_size),)](
        req_to_token,
        req_pool_indices_tensor,
        prefix_lens_tensor,
        output,
        num_requests,
        row_stride,
        block_size,
        version != "v0",
        narrow_address,
        num_warps=4,
    )
    return output


__all__ = ["get_last_loc_triton_safe"]

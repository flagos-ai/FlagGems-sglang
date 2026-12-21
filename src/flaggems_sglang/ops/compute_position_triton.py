# Copyright 2023-2024 SGLang Team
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

"""Generic Triton baseline from SGLang's forward_batch_info.py."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compute_position_triton_kernel(
    positions_ptr,
    start_offsets_ptr,
    prefix_lens_ptr,
    extend_lens_ptr,
    prefix_stride,
    length_stride,
    HAS_PREFIX: tl.constexpr,
):
    BLOCK_TOKENS: tl.constexpr = 512
    request_idx_i32 = tl.program_id(0)
    request_idx = request_idx_i32.to(tl.int64)
    prefix_length = tl.full((), 0, tl.int64)
    if HAS_PREFIX:
        prefix_length = tl.load(
            prefix_lens_ptr + request_idx * prefix_stride
        ).to(tl.int64)
    request_length = tl.load(extend_lens_ptr + request_idx * length_stride).to(
        tl.int32
    )
    request_start = tl.full((), 0, tl.int64)
    for preceding_request in range(request_idx_i32):
        request_start += tl.load(
            extend_lens_ptr + preceding_request.to(tl.int64) * length_stride
        ).to(tl.int64)

    for tile_idx in range(tl.cdiv(request_length, BLOCK_TOKENS)):
        token_offsets = tl.arange(0, BLOCK_TOKENS) + tile_idx * BLOCK_TOKENS
        token_offsets_i64 = token_offsets.to(tl.int64)
        tl.store(
            positions_ptr + request_start + token_offsets_i64,
            prefix_length + token_offsets_i64,
            mask=token_offsets < request_length,
        )
    tl.store(start_offsets_ptr + request_idx, request_start.to(tl.int32))


def compute_position_triton(
    extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum
):
    """Return the packed token positions and exclusive request offsets."""
    num_requests = extend_seq_lens.numel()
    positions = torch.empty(
        extend_seq_lens_sum, dtype=torch.int64, device=extend_seq_lens.device
    )
    start_offsets = torch.empty(
        num_requests, dtype=torch.int32, device=extend_seq_lens.device
    )
    if num_requests:
        _compute_position_triton_kernel[(num_requests,)](
            positions,
            start_offsets,
            extend_prefix_lens,
            extend_seq_lens,
            extend_prefix_lens.stride(0),
            extend_seq_lens.stride(0),
            extend_prefix_lens.numel() == num_requests,
        )
    return positions, start_offsets


__all__ = ["compute_position_triton"]

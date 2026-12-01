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

"""Ascend-friendly reference for moe/ep_scatter.

The scatter itself only moves fp8 payload bytes and fp32 scales; the math is
identical to the default reference. Two aclnn kernels are missing on NPU:

* ``aclnnInplaceCopy`` has no fp8e4m3fn kernel, so a fp8-to-fp8 clone or row
  copy must go through a uint8 view (or the CPU).
* advanced indexing (``t[rows]``) on a fp8 tensor raises
  ``index_high_dims_op_api`` — index through the uint8 view instead.

The payload is byte-exact either way, so results are unchanged.
"""

import torch


def reference(
    recv_x,
    recv_x_scale,
    recv_topk,
    num_recv_tokens_per_expert,
    num_valid_tokens_per_expert,
    expert_start_loc,
    output_tensor,
    output_tensor_scale,
    m_indices,
    output_index,
):
    num_experts = num_recv_tokens_per_expert.shape[0]
    t, topk = recv_topk.shape
    hidden = recv_x.shape[1]

    # Pass 1: padded-per-expert start offsets, and the m_indices map (expert id
    # for the valid rows of each expert's slab, -1 for its padding tail).
    counts = num_recv_tokens_per_expert.to(torch.int64)
    starts = torch.cumsum(counts, 0) - counts
    m_out = m_indices.clone()
    for e in range(num_experts):
        s = int(starts[e])
        pad = int(counts[e])
        valid = int(num_valid_tokens_per_expert[e])
        idx = torch.arange(pad, device=m_indices.device)
        m_out[s : s + pad] = torch.where(
            idx < valid,
            torch.full_like(idx, e, dtype=m_out.dtype),
            torch.full_like(idx, -1, dtype=m_out.dtype),
        )

    # Pass 2: every (token, slot) with a non-negative expert claims the next
    # free row of that expert's slab, token-major.
    out_u8 = output_tensor.view(torch.uint8)
    recv_u8 = recv_x.view(torch.uint8)
    out_s = output_tensor_scale.clone()
    out_idx = output_index.clone()
    ids = recv_topk.to(torch.int64)
    cursor = starts.clone()
    for ti in range(t):
        for j in range(topk):
            e = int(ids[ti, j])
            if e < 0:
                continue
            dest = int(cursor[e])
            cursor[e] += 1
            out_u8[dest] = recv_u8[ti]
            if recv_x_scale is not None:
                out_s[dest] = recv_x_scale[ti]
            out_idx[ti, j] = dest

    return (
        cursor.to(expert_start_loc.dtype),
        output_tensor,
        output_tensor_scale,
        m_out,
        out_idx,
    )


__all__ = ["reference"]

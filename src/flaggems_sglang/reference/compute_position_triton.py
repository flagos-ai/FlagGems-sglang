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

import torch


def reference(extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum):
    num_requests = extend_seq_lens.numel()
    has_prefix = extend_prefix_lens.numel() == num_requests
    request_ends = torch.cumsum(extend_seq_lens, dim=0)
    request_starts = torch.zeros_like(request_ends)
    request_starts[1:] = request_ends[:-1]
    positions = torch.empty(
        extend_seq_lens_sum, dtype=torch.int64, device=extend_seq_lens.device
    )
    for request_idx in range(num_requests):
        request_length = int(extend_seq_lens[request_idx])
        prefix_length = (
            int(extend_prefix_lens[request_idx]) if has_prefix else 0
        )
        request_start = int(request_starts[request_idx])
        positions[request_start : request_start + request_length] = (
            torch.arange(
                prefix_length,
                prefix_length + request_length,
                dtype=torch.int64,
                device=extend_seq_lens.device,
            )
        )
    return positions, request_starts.to(torch.int32)

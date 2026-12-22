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

"""PyTorch reference for query copies and index padding."""

import torch


def reference(
    q: torch.Tensor, indices: torch.Tensor, padded_width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not (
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
    ):
        raise ValueError(
            "unsupported Q/indices layout for fused decode-input copy"
        )
    rows, width = indices.shape
    padded = indices.new_full((rows, padded_width), -1)
    padded[:, :width].copy_(indices)
    return q.contiguous(), padded

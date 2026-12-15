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

"""PyTorch decomposition for pooled-index expansion."""

import torch


def reference(pooled, lengths, active_rows):
    length = lengths[:, None]
    live = (
        torch.arange(pooled.shape[0], device=pooled.device)[:, None]
        < active_rows
    )
    good = live & (pooled >= 0) & (pooled < length // 4)
    lanes = torch.arange(4, dtype=torch.int32, device=pooled.device)
    expanded = torch.where(
        good[:, :, None], pooled[:, :, None] * 4 + lanes, -1
    ).flatten(1)
    offset = torch.arange(8, dtype=torch.int32, device=pooled.device)
    tail = length - length % 4 + offset
    return torch.cat(
        (expanded, torch.where(live & (tail < length), tail, -1)), dim=1
    )

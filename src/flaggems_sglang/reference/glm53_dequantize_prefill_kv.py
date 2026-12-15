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

"""PyTorch reference for gathering no-RoPE FP8 pages."""

import torch


def reference(packed, physical, *, tile_rows=4):
    payload = (
        packed.view(torch.uint8)
        .reshape(-1, 528)
        .index_select(0, physical.long())
    )
    values = payload[:, :512].view(torch.float8_e4m3fn).float()
    scale = payload[:, 512:].view(torch.float32).repeat_interleave(128, dim=1)
    return (values * scale).bfloat16().unsqueeze(1)

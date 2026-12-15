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

"""PyTorch reference for the active-row SwiGLU contract."""

import torch


def reference(
    x, group_list, group_list_type, need_quant=True, do_limit=False, limit=7.0
):
    gate, up = x.float().chunk(2, dim=1)
    gate = gate * gate.sigmoid()
    if do_limit:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    values = gate * up
    if not need_quant:
        return values.to(x.dtype), x.new_empty(
            (x.shape[0],), dtype=torch.float32
        )
    scales = values.abs().amax(dim=1) / 127.0
    denom = torch.where(scales > 0, scales, 1.0)
    quant = (values / denom[:, None] + 0.5).floor().clamp(-128, 127)
    return quant.to(torch.int8), scales

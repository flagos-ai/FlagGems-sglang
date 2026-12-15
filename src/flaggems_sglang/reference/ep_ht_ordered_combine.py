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


def reference(peer_partials, slots):
    peers, capacity, hidden = peer_partials.shape
    acc = torch.zeros(
        (slots.shape[1], hidden), dtype=torch.float32, device=peer_partials.device
    )
    if capacity:
        for peer in range(peers):
            index = slots[peer]
            live = (index >= 0) & (index < capacity)
            value = peer_partials[peer, index.clamp(0, capacity - 1).long()]
            acc += torch.where(live[:, None], value.float(), 0.0)
    return acc.to(torch.bfloat16)

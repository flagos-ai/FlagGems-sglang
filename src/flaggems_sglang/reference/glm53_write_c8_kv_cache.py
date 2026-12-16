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

"""Pack C8 records in PyTorch before copying them to physical slots."""

import torch


def pack_records(latent):
    values = latent.float().reshape(latent.shape[0], 4, 128)
    amax = values.abs().amax(dim=-1)
    scales = amax * (1.0 / 127.0)
    inverse = 127.0 / torch.where(amax > 0, amax, 1.0)
    quant = (values * inverse.unsqueeze(-1)).round().to(torch.int8)
    packed = latent.new_zeros((latent.shape[0], 656), dtype=torch.int8)
    packed[:, :512] = quant.flatten(1)
    packed[:, 640:].view(torch.float32).copy_(scales)
    return packed


def reference(latent, block_slots, cache, *, row_tile=8):
    offsets = torch.arange(row_tile, device=latent.device, dtype=torch.int64)
    locations = (block_slots.long()[:, None] + offsets).flatten()[
        : latent.shape[0]
    ]
    live = (
        (block_slots[:, None] >= 0)
        .expand(-1, row_tile)
        .flatten()[: latent.shape[0]]
    )
    cache.index_copy_(0, locations[live], pack_records(latent)[live])

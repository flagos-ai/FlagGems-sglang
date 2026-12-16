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

"""Enflame-friendly reference for dsa/dequantize_k_cache_paged.

aten advanced indexing on fp8 tensors reads wrong rows on GCU, so the gather
uses index_select. The math is unchanged.
"""

import torch


def reference(quant_k_cache, page_table_1_flattened, group_size=128):
    quant_k_cache = quant_k_cache.view(-1, quant_k_cache.shape[-1])
    num_tiles = 512 // group_size

    idx = page_table_1_flattened.long()
    gathered = torch.index_select(quant_k_cache, 0, idx)

    output = torch.empty(
        gathered.shape[0],
        576,
        dtype=torch.bfloat16,
        device=quant_k_cache.device,
    )
    input_nope_q = gathered[:, :512]
    input_nope_s = gathered[:, 512 : 512 + num_tiles * 4].view(torch.float32)
    input_rope = gathered[:, 512 + num_tiles * 4 :].view(torch.bfloat16)
    output[:, 512:] = input_rope

    for tile_idx in range(num_tiles):
        lo = tile_idx * group_size
        hi = lo + group_size
        cur_nope = input_nope_q[:, lo:hi].to(torch.float32)
        cur_scale = input_nope_s[:, tile_idx].unsqueeze(-1)
        output[:, lo:hi] = cur_nope * cur_scale

    return output.unsqueeze(1)


__all__ = ["reference"]

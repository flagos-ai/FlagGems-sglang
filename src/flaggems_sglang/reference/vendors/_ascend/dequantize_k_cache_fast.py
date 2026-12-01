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

"""Ascend-friendly reference for dsa/dequantize_k_cache_fast.

torch_npu's device-side fp8 casts fail (aclnnInplaceCopy has no
fp8e4m3fn kernel), so the fp8 cache rows are moved to CPU as raw
uint8 bytes, decoded there, and the bf16 result is moved back.
The math is unchanged.
"""

import torch

_FP8_DTYPE = torch.float8_e4m3fn
_DIM_NOPE = 512
_DIM_ROPE = 64


def reference(quant_k_cache, group_size=128):
    num_tokens = quant_k_cache.shape[0]
    num_tiles = _DIM_NOPE // group_size

    output = torch.empty(
        (num_tokens, _DIM_NOPE + _DIM_ROPE),
        dtype=torch.bfloat16,
        device=quant_k_cache.device,
    )

    # 656 bytes per row: [512 nope fp8 | 4 fp32 scales | 64 bf16 rope]. The
    # scale and rope fields are bit-cast out of the fp8 storage, not
    # numerically converted. Move the whole row to CPU as uint8 first:
    # strided fp8 slices cannot be read on the NPU.
    bytes_cpu = quant_k_cache.view(torch.uint8).cpu()

    nope_q_u8 = bytes_cpu[:, :_DIM_NOPE]
    nope_s = bytes_cpu[
        :, _DIM_NOPE : _DIM_NOPE + num_tiles * 4
    ].view(torch.float32)
    rope = bytes_cpu[:, _DIM_NOPE + num_tiles * 4 :].view(
        torch.bfloat16
    )
    output[:, _DIM_NOPE:] = rope.npu()

    for tile_idx in range(num_tiles):
        lo = tile_idx * group_size
        hi = lo + group_size
        cur_nope = (
            nope_q_u8[:, lo:hi]
            .view(_FP8_DTYPE)
            .to(torch.float32)
        )
        cur_scale = nope_s[:, tile_idx].unsqueeze(-1)
        output[:, lo:hi] = (cur_nope * cur_scale).npu()

    return output


__all__ = ["reference"]

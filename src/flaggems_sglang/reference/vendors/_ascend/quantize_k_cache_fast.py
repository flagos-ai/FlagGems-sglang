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

"""Ascend-friendly reference for dsa/quantize_k_cache_fast.

torch_npu's ``aclnnInplaceCopy``/``ViewCopy`` do not implement the
fp8e4m3fn dtype, so any device-side cast into or out of fp8 fails. The
math is unchanged: quantize in float32 on CPU, move the byte-exact
uint8 rows to NPU, and view the packed buffer as fp8 at the end.
"""

import torch

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_FP8_MIN = -448.0


def reference(k_nope, k_rope, group_size=128):
    num_tokens, dim_nope = k_nope.shape
    dim_rope = k_rope.shape[1]
    num_tiles = dim_nope // group_size

    output_u8 = torch.empty(
        num_tokens,
        dim_nope + num_tiles * 4 + k_rope.element_size() * dim_rope,
        dtype=torch.uint8,
        device=k_nope.device,
    )
    output_rope = output_u8[:, dim_nope + num_tiles * 4 :].view(torch.bfloat16)
    output_rope[:] = k_rope

    # Quantization math on CPU: device fp8 casts are unsupported.
    k_nope_cpu = k_nope.cpu().float()
    for tile_idx in range(num_tiles):
        lo = tile_idx * group_size
        hi = lo + group_size
        tile = k_nope_cpu[:, lo:hi]
        # No eps floor here: the fast kernel deliberately omits the one the
        # generic _quantize_k_cache_ref applies.
        scale = tile.abs().amax(dim=-1) / _FP8_MAX
        output_u8[
            :,
            dim_nope + tile_idx * 4 : dim_nope + tile_idx * 4 + 4,
        ] = (
            scale.unsqueeze(-1).view(torch.uint8).npu()
        )

        quant = (tile / scale.unsqueeze(-1)).clamp(_FP8_MIN, _FP8_MAX)
        output_u8[:, lo:hi] = quant.to(_FP8_DTYPE).view(torch.uint8).npu()

    return output_u8.view(_FP8_DTYPE)


__all__ = ["reference"]

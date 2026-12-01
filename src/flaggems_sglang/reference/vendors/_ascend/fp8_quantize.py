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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Ascend-friendly reference for quantization/fp8_quantize.

torch_npu's ``aclnnInplaceCopy`` does not implement the fp8e4m3fn dtype, so
the plain ``.to(fp8_dtype)`` cast fails on device. The math is unchanged:
scale and clamp in float32 on NPU, then do the final narrow cast on CPU
and move the byte-exact result back.
"""

import torch


def reference(x, scale_inv, fp8_dtype):
    fp8_max = torch.finfo(fp8_dtype).max
    y = (x.to(torch.float32) * scale_inv).clamp(-fp8_max, fp8_max)
    # fp8 casts must happen off-device on Ascend; uint8 keeps the bytes
    # intact for the device round trip.
    return (
        y.cpu()
        .to(fp8_dtype)
        .view(torch.uint8)
        .npu()
        .view(fp8_dtype)
    )

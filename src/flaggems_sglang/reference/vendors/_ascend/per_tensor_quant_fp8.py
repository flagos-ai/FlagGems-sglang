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

"""Ascend-friendly reference for quantization/per_tensor_quant_fp8.

torch_npu's ``aclnnInplaceCopy`` does not implement the fp8e4m3fn dtype, so
the plain ``.to(torch.float8_e4m3fn)`` cast fails on device. The math is
unchanged: compute the per-tensor scale and quantized values in float32 on
NPU, then do the final narrow cast on CPU and move the byte-exact result
back.
"""

import torch

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_FP8_MIN = -448.0


def reference(input, output_q, output_s, is_static):
    fp8_max = torch.finfo(_FP8_DTYPE).max
    if is_static:
        scale = output_s.clone().float()
    else:
        scale = (input.float().abs().amax() / fp8_max).reshape(1)
    y = (input.float() / scale).clamp(_FP8_MIN, _FP8_MAX)
    # fp8 casts must happen off-device on Ascend; uint8 keeps the bytes
    # intact for the device round trip.
    q = (
        y.cpu()
        .to(_FP8_DTYPE)
        .view(torch.uint8)
        .npu()
        .view(_FP8_DTYPE)
    )
    return q, scale.reshape(output_s.shape).float()

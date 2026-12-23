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

"""Ascend-friendly reference for quantization/triton_scaled_mm.

The math is identical to the default reference: an exact float32 GEMM on the
dequantized inputs, scaled by ``scale_a``/``scale_b`` and (optionally) a bias.
Neither fp8 upcasts nor downcasts are implemented by aclnnInplaceCopy on
device, so both casts run on CPU and the raw bytes move back to the device.
"""

import torch


def reference(input, weight, scale_a, scale_b, out_dtype, bias=None):
    a = input.cpu().to(torch.float32).npu()
    b = weight.cpu().to(torch.float32).npu()
    out = torch.mm(a, b)
    out = scale_a.to(torch.float32) * out * scale_b.to(torch.float32).T
    if bias is not None:
        out = out + bias.to(torch.float32)
    if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return out.cpu().to(out_dtype).npu()
    return out.to(out_dtype)

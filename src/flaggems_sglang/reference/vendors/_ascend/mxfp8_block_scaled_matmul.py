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

"""Ascend-friendly reference for quantization/mxfp8_block_scaled_matmul.

The math is identical to the default reference: dequantize the mx-block-scaled
fp8 operands (fp32 mantissa times an exact power of two per 32-element group),
run the GEMM in float32 and cast to ``output_dtype``. fp8 upcasts are not
implemented by aclnnInplaceCopy on device, so they run on CPU and the raw
bytes move back to the device.
"""

import torch


def reference(a, a_scale, b, b_scale, output_dtype):
    a_deq = a.cpu().to(torch.float32).npu() * torch.exp2(
        a_scale.to(torch.float32) - 127
    ).repeat_interleave(32, dim=1)
    b_deq = b.cpu().to(torch.float32).npu() * torch.exp2(
        b_scale.to(torch.float32) - 127
    ).repeat_interleave(32, dim=1)
    out = a_deq @ b_deq.t()
    if output_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return out.cpu().to(output_dtype).npu()
    return out.to(output_dtype)

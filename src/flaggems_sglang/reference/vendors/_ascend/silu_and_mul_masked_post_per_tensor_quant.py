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

"""Ascend-friendly reference for moe/silu_and_mul_masked_post_per_tensor_quant.

torch_npu's ``aclnnInplaceCopy`` does not implement the fp8e4m3fn dtype, so
``torch.zeros(..., dtype=fp8)`` and ``.to(fp8)`` casts fail on device. The
math is unchanged: compute activation in float32 on NPU, then do the
final narrow cast on CPU and move the byte-exact result back.
"""

import torch

_FP8_DTYPE = torch.float8_e4m3fn


def reference(input, masked_m, scale):
    num_experts, max_tokens, hidden2 = input.shape
    hidden = hidden2 // 2
    fp8_max = torch.finfo(_FP8_DTYPE).max
    fp8_min = -fp8_max
    # The baseline always reads element 0: one scalar for the whole call.
    s = scale.reshape(()).float()

    # aclnnInplaceZero has no fp8e4m3fn kernel on Ascend; allocate int8 and
    # view as fp8 (bytes are identical to a zeroed fp8 buffer).
    out = torch.zeros(
        num_experts, max_tokens, hidden, dtype=torch.int8, device=input.device
    ).view(_FP8_DTYPE)
    for e in range(num_experts):
        n = int(masked_m[e].item())
        if n <= 0:
            continue
        gate = input[e, :n, :hidden].float()
        up = input[e, :n, hidden:].float()
        val = gate * torch.sigmoid(gate) * up
        # fp8 casts must happen off-device on Ascend; int8 keeps the bytes
        # intact for the device round trip.
        out[e, :n] = (
            (val / s)
            .clamp(fp8_min, fp8_max)
            .cpu()
            .to(_FP8_DTYPE)
            .view(torch.uint8)
            .npu()
            .view(_FP8_DTYPE)
        )

    return out

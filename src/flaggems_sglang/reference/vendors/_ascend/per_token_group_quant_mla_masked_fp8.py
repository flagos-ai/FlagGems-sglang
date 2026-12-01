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

"""Ascend-friendly reference for quantization/per_token_group_quant_mla_masked_fp8.

torch_npu has no fp8e4m3fn kernels for zeros (``aclnnInplaceZero`` error
161002) or for the fp8 cast/copy family, so both the fp8 allocation and the
final narrow cast fail on device. The math is unchanged: compute per-group
scales and quantized float32 values on NPU, do the allocation-as-uint8 and
the narrow cast via CPU, then move the byte-exact result back and view it
as fp8.
"""

import torch

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = float(torch.finfo(_FP8_DTYPE).max)


def reference(x, group_size, eps):
    b, m, k = x.shape
    aligned_m = (m + 255) // 256 * 256  # 256 is the gemm's max block_m
    num_tiles_k = k // group_size

    x32 = x.to(torch.float32).reshape(b, m, num_tiles_k, group_size)
    absmax = x32.abs().amax(dim=-1).clamp(min=eps)
    scale = absmax / _FP8_MAX
    q = (x32 / scale[..., None]).clamp(-_FP8_MAX, _FP8_MAX)

    # fp8 casts/zeros must happen off-device on Ascend; uint8 keeps the
    # bytes intact for the device round trip.
    q_bytes = (
        q.reshape(b, m, k)
        .cpu()
        .to(_FP8_DTYPE)
        .view(torch.uint8)
        .npu()
    )
    x_q = torch.zeros(
        (b, aligned_m, k), dtype=torch.uint8, device=x.device
    )
    x_q[:, :m] = q_bytes
    x_q = x_q.view(_FP8_DTYPE)
    x_s = torch.zeros(
        (b, aligned_m, num_tiles_k), dtype=torch.float32, device=x.device
    )
    x_s[:, :m] = scale
    masked_m = torch.full((b,), m, dtype=torch.int32, device=x.device)

    return x_q, x_s, masked_m, m, aligned_m

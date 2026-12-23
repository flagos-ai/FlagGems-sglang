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

"""Ascend-friendly reference for quantization/to_mxfp8.

torch_npu's ``aclnnInplaceCopy`` does not implement the fp8e4m3fn dtype, so
the plain ``.to(torch.float8_e4m3fn)`` cast fails on device. The math is
unchanged: compute per-block power-of-two scales and quantized values in
float32 on NPU, then do the final narrow cast on CPU and move the
byte-exact result back.
"""

import torch

_BLOCK = 32


def reference(x):
    orig = x.shape
    x2d = x.contiguous().reshape(-1, orig[-1]).float()
    blocks = x2d.reshape(x2d.shape[0], -1, _BLOCK)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-30)
    scale_biased = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(
        0.0, 254.0
    )
    # NOTE: torch.exp2/ldexp on this NPU are 1 ulp low for integer exponents
    # (exp2(-7) = 0.0078124995...), which shifts values sitting exactly on an
    # fp8 rounding boundary. The kernel derives the scale from the biased
    # exponent bits, which is exact, so build the divisor the same way.
    descale = (scale_biased.to(torch.int32) << 23).view(torch.float32)
    y = (blocks / descale[..., None]).clamp(-448.0, 448.0)
    # fp8 casts must happen off-device on Ascend; uint8 keeps the bytes
    # intact for the device round trip.
    xq = (
        y.cpu()
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .npu()
        .view(torch.float8_e4m3fn)
        .reshape(orig)
    )
    scale = scale_biased.to(torch.uint8).reshape(
        *orig[:-1], orig[-1] // _BLOCK
    )
    return xq, scale

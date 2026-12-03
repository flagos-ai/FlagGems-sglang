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

"""Ascend-friendly reference for dsa/act_quant.

torch_npu's ``aclnnInplaceCopy`` does not implement the fp8e4m3fn dtype, so
the plain ``.to(torch.float8_e4m3fn)`` cast fails on device. The math is
unchanged: compute scales and quantized values in float32 on NPU, then do
the final narrow cast on CPU and move the byte-exact result back.
"""

import torch

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_FP8_MIN = -448.0


def _exact_exp2_int(exp_tensor):
    exp_int = exp_tensor.to(torch.int32)
    bits = (exp_int + 127).clamp(1, 254) << 23
    return bits.view(torch.float32)


def reference(x, block_size=128, scale_fmt=None):
    round_scale = scale_fmt is not None
    orig_shape = x.shape
    n = orig_shape[-1]

    x_flat = x.reshape(-1, n).float()
    m = x_flat.shape[0]
    x_g = x_flat.view(m, n // block_size, block_size)

    amax = x_g.abs().amax(dim=-1).clamp(min=1e-4)
    if round_scale:
        scale = _exact_exp2_int(torch.ceil(torch.log2(amax / _FP8_MAX)))
    else:
        scale = amax / _FP8_MAX

    y = (x_g / scale.unsqueeze(-1)).clamp(_FP8_MIN, _FP8_MAX)
    # fp8 casts must happen off-device on Ascend; int8 keeps the bytes intact
    # for the device round trip.
    y = (
        y.cpu()
        .to(_FP8_DTYPE)
        .view(torch.uint8)
        .npu()
        .view(_FP8_DTYPE)
        .view(m, n)
        .view(orig_shape)
    )
    s = scale.view(*orig_shape[:-1], n // block_size)

    return y, s

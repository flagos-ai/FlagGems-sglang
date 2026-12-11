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

import torch


def reference(gate_up, active_rows, *, swiglu_limit=None, keep_fp32=False):
    gate, up = gate_up.float().chunk(2, dim=-1)
    if swiglu_limit is not None:
        gate, up = gate.clamp(max=swiglu_limit), up.clamp(
            -swiglu_limit, swiglu_limit
        )
    values = gate * gate.sigmoid() * up
    if not keep_fp32:
        values = values.bfloat16().float()
    grouped = values.unflatten(-1, (-1, 128))
    scales = grouped.abs().amax(-1).clamp_min(1e-10) / 448
    quant = (grouped * scales.reciprocal()[..., None]).clamp(-448, 448)
    # Values outside the active interval are unspecified.
    return quant.flatten(-2).to(torch.float8_e4m3fn), scales.transpose(
        -1, -2
    ).contiguous().transpose(-1, -2)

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

from .fp8_prefill_moe_plan import projection, quantize


def _filtered_swiglu(gate, value):
    gate = gate.clamp(max=10.0)
    # SGLang's filtered SwiGLU materializes SiLU as BF16 before multiplication.
    activated = (gate * gate.sigmoid()).bfloat16().float()
    return (activated * value.clamp(-10.0, 10.0)).bfloat16()


def reference(
    activation,
    up,
    down,
    a_scale,
    up_scale,
    down_scale,
    weights,
    routes,
    routed_scale,
):
    a = activation.float()
    rows, hidden = a.shape
    k = weights.shape[1]
    partial = torch.zeros(
        (rows * k, hidden), dtype=torch.bfloat16, device=activation.device
    )
    for expert, route in routes:
        token = route // k
        gate_up = (
            projection(
                a.index_select(0, token),
                a_scale.index_select(0, token),
                up[expert],
                up_scale[expert],
            )
            .bfloat16()
            .float()
        )
        gate, value = gate_up.chunk(2, dim=-1)
        intermediate = _filtered_swiglu(gate, value)
        packed, scale = quantize(intermediate)
        result = projection(packed, scale, down[expert], down_scale[expert])
        result = result * weights.flatten().index_select(0, route)[:, None]
        partial.index_copy_(0, route, result.bfloat16())
    partial = partial.view(rows, k, hidden)
    combined = partial[:, 0].float()
    for slot in range(1, k):
        combined = combined + partial[:, slot].float()
    return (combined * routed_scale).bfloat16()

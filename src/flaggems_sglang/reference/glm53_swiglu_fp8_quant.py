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

"""Separate SwiGLU and group quantization with BF16 rounding."""

import torch


def reference(gate_up, expert_ids, *, groups_per_program=8):
    gate, up = gate_up.float().chunk(2, dim=1)
    gate = gate.clamp(max=10)
    activated = (gate * gate.sigmoid()).bfloat16().float()
    value = (
        (activated * up.clamp(-10, 10)).bfloat16().float().reshape(-1, 16, 128)
    )
    scale = value.abs().amax(dim=-1).clamp_min(1e-10) / 448
    q = (value * scale.reciprocal()[:, :, None]).clamp(-448, 448)
    return q.flatten(1).to(torch.float8_e4m3fn), scale

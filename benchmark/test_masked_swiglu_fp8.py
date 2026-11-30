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

import pytest
import torch

from tests._glm53_fp8_moe import FP8, musa_ops

from ._glm53_fp8_moe import measure


@pytest.mark.masked_swiglu_fp8
@pytest.mark.parametrize("shape", [(36, 64, 2048), (36, 320, 2048)])
def test_perf_masked_swiglu_fp8(shape):
    (op,) = musa_ops("masked_swiglu_fp8")
    experts, tokens, hidden = shape
    torch.manual_seed(136)
    data = torch.randn(
        (experts, tokens, 2 * hidden), dtype=torch.bfloat16, device="musa"
    )
    active = torch.full((experts,), tokens, dtype=torch.int32, device="musa")

    def torch_swiglu_then_quantize():
        gate, up = data.float().chunk(2, dim=-1)
        gate = gate.clamp(max=10)
        values = (gate * gate.sigmoid() * up.clamp(-10, 10)).bfloat16().float()
        groups = values.view(experts, tokens, hidden // 128, 128)
        scales = groups.abs().amax(-1).clamp_min(1.0e-10) / 448
        data_fp8 = (groups * scales.reciprocal()[..., None]).clamp(-448, 448)
        return data_fp8.view_as(values).to(FP8), scales.transpose(
            -1, -2
        ).contiguous().transpose(-1, -2)

    def fused():
        return op(data, active, swiglu_limit=10.0)

    measure(
        shape,
        {"torch": torch_swiglu_then_quantize, "fused": fused},
        graph=True,
    )

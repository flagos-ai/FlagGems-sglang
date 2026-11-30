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

from ._glm53_fp8_moe import FP8, musa_ops, replay_with_updates


@pytest.mark.masked_swiglu_fp8
@pytest.mark.parametrize(
    "shape,limit,keep_fp32",
    [
        ((4, 7, 384), 10.0, False),
        ((36, 64, 2048), None, False),
        ((36, 320, 2048), 10.0, True),
    ],
)
def test_masked_swiglu_fp8(shape, limit, keep_fp32):
    (op,) = musa_ops("masked_swiglu_fp8")
    experts, tokens, hidden = shape
    row = torch.arange(2 * hidden).remainder(19).float().sub_(9).mul_(1.5)
    host = row.bfloat16().expand(experts, tokens, -1).contiguous()
    data = host.to("musa")
    active = torch.zeros(experts, dtype=torch.int32, device="musa")

    def forward():
        return op(data, active, swiglu_limit=limit, keep_fp32=keep_fp32)

    def step(index, graph, output):
        counts = (torch.arange(experts) + index * 3).remainder(min(tokens, 9))
        active.copy_(counts.to(torch.int32))
        graph.replay()
        quant, scales = output
        gate, up = host.float().chunk(2, dim=-1)
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        value = gate * gate.sigmoid() * up
        if not keep_fp32:
            value = value.bfloat16().float()
        blocks = value.reshape(experts, tokens, hidden // 128, 128)
        expected_scale = blocks.abs().amax(-1).clamp_min(1.0e-10) / 448
        expected = (blocks * expected_scale.reciprocal()[..., None]).clamp(
            -448, 448
        )
        expected = expected.reshape_as(value).to(FP8).view(torch.uint8)
        live = torch.arange(tokens)[None, :] < counts[:, None]
        assert scales.stride() == (tokens * (hidden // 128), 1, tokens)
        torch.testing.assert_close(
            quant.view(torch.uint8).cpu()[live], expected[live], rtol=0, atol=0
        )
        torch.testing.assert_close(
            scales.cpu()[live], expected_scale[live], rtol=1e-6, atol=1e-10
        )

    replay_with_updates(forward, step)

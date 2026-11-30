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

from ._glm53_fp8_moe import musa_ops, replay_with_updates


@pytest.mark.moe_topk_from_sigmoid_scores
@pytest.mark.parametrize("rows", [1, 12, 40, 256, 4096])
def test_moe_topk_from_sigmoid_scores(rows):
    (op,) = musa_ops("moe_topk_from_sigmoid_scores")
    cols = torch.arange(288)
    bias = ((cols * 37 % 293) - 146).float() * 0.02
    bias_device = bias.to("musa")
    trial = (torch.arange(rows)[:, None] * 17 + cols * 29) % 293 - 146
    scores = torch.zeros((rows, 288), dtype=torch.float32, device="musa")

    def forward():
        return op(scores, bias_device)

    def step(index, graph, output):
        values = ((trial if index else trial.flip(1)) * 0.0001).sigmoid()
        scores.copy_(values)
        graph.replay()
        weights, ids = output
        selected = (values + bias).argsort(dim=-1, descending=True)[:, :8]
        expected = values.gather(-1, selected)
        expected = expected / (expected.sum(dim=-1, keepdim=True) + 1e-20)
        torch.testing.assert_close(ids.cpu(), selected.int(), rtol=0, atol=0)
        torch.testing.assert_close(
            weights.cpu(), expected, rtol=2e-6, atol=1e-7
        )

    replay_with_updates(forward, step)

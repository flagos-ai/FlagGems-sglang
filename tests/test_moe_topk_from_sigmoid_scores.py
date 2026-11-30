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

from flaggems_sglang.reference import get_reference

from ._glm53_fp8_moe import musa_ops, replay_with_updates


@pytest.mark.moe_topk_from_sigmoid_scores
@pytest.mark.parametrize("rows", [1, 12, 40, 256, 4096])
def test_moe_topk_from_sigmoid_scores(rows):
    (op,) = musa_ops("moe_topk_from_sigmoid_scores")
    cols = torch.arange(288)
    bias = ((cols * 37 % 293) - 146).float() * 0.00002
    bias_device = bias.to("musa")
    trial = (torch.arange(rows)[:, None] * 17 + cols * 29) % 293 - 146
    scores = torch.zeros((rows, 288), dtype=torch.float32, device="musa")

    def forward():
        return op(scores, bias_device)

    def step(index, graph, output):
        values = ((trial if index else trial.flip(1)) * 0.0125).sigmoid()
        if index == 2:
            values.fill_(0.25)
            bias_device.zero_()
        scores.copy_(values)
        weights, ids = output
        weights.fill_(float("nan"))
        ids.fill_(-999)
        graph.replay()
        ref = get_reference("moe_topk_from_sigmoid_scores")
        expected, selected = ref(
            values, torch.zeros_like(bias) if index == 2 else bias
        )
        torch.testing.assert_close(ids.cpu(), selected.int(), rtol=0, atol=0)
        torch.testing.assert_close(
            weights.cpu(), expected, rtol=2e-6, atol=1e-7
        )

    replay_with_updates(forward, step, replays=3)

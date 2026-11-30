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

from tests._glm53_fp8_moe import musa_ops

from ._glm53_fp8_moe import measure


@pytest.mark.moe_topk_from_sigmoid_scores
@pytest.mark.parametrize("rows", [1, 40, 4096])
def test_perf_moe_topk_from_sigmoid_scores(rows):
    (op,) = musa_ops("moe_topk_from_sigmoid_scores")
    torch.manual_seed(136)
    scores = torch.rand((rows, 288), device="musa")
    bias = torch.rand((288,), device="musa") * 0.125

    def torch_topk():
        ids = (scores + bias).topk(8, dim=-1).indices
        weights = scores.gather(-1, ids)
        return weights / (weights.sum(-1, keepdim=True) + 1.0e-20), ids.int()

    measure(
        rows,
        {"torch": torch_topk, "fused": lambda: op(scores, bias)},
        graph=True,
    )

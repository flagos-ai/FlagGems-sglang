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

from ._glm53_fp8_moe import (
    FP8,
    GROUP,
    HIDDEN,
    INNER,
    TOP_K,
    musa_ops,
    replay_with_updates,
    routing,
    sparse_projection,
)


@pytest.mark.fp8_prefill_moe_plan
@pytest.mark.parametrize(
    "rows,down", [(256, False), (1024, True), (4096, False), (4096, True)]
)
def test_fp8_prefill_moe_plan(rows, down):
    make_plan, run = musa_ops(
        "fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan"
    )
    pytest.importorskip("triton.experimental.tle.language")
    width = INNER if down else HIDDEN
    count = rows * TOP_K if down else rows
    device = torch.device("musa")
    weight, weight_scale, expert_scale = sparse_projection(width, device)
    data = torch.zeros(
        (count, width),
        dtype=torch.bfloat16 if down else torch.uint8,
        device=device,
    )
    scale = (
        None
        if down
        else torch.full((count, width // GROUP), 0.5, device=device)
    )
    activation = data if down else data.view(FP8)
    ids, probabilities = routing(rows)
    ids_device = ids.to(device)
    weights = probabilities.to(device)
    out = torch.empty(
        (rows * TOP_K, HIDDEN), dtype=torch.bfloat16, device=device
    )
    plan, workspace = make_plan(
        activation,
        weight,
        scale,
        weight_scale,
        ids_device,
        weights,
        top_k=1 if down else TOP_K,
        mul_routed_weight=down,
    )
    assert workspace is not None

    def forward():
        run(plan, activation, scale, ids_device, weights, out)
        return out

    def step(index, graph, result):
        current, _ = routing(rows, shift=11 * index)
        ids_device.copy_(current)
        data[:, 0].fill_(
            (-0.5 if index else 0.5) if down else (184 if index else 56)
        )
        graph.replay()
        scale_values = expert_scale[current.clamp_min(0).long()]
        values = (-0.5 if index else 0.5) * scale_values
        if down:
            # Quant-pack applies the per-row scale before the routing weight.
            group_scale = torch.tensor(0.5, dtype=torch.float32) / 448
            dot = (-448 if index else 448) * (group_scale * scale_values)
            values = dot * probabilities
        expected = values.masked_fill(current < 0, 0).reshape(-1).bfloat16()
        samples = torch.arange(0, rows * TOP_K, 53, device=device)
        torch.testing.assert_close(
            result.index_select(0, samples).cpu(),
            expected[::53, None].expand(-1, HIDDEN),
            rtol=0,
            atol=0,
        )

    replay_with_updates(forward, step)

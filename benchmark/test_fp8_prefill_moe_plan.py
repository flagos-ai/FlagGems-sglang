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

from tests._glm53_fp8_moe import (
    FP8,
    GROUP,
    HIDDEN,
    INNER,
    TOP_K,
    musa_ops,
    routing,
    sparse_projection,
)

from ._glm53_fp8_moe import measure


@pytest.mark.fp8_prefill_moe_plan
@pytest.mark.parametrize(
    "rows,down",
    [
        (512, False),
        (1024, False),
        (2048, False),
        (4096, False),
        (1024, True),
        (2048, True),
        (4096, True),
    ],
)
def test_perf_fp8_prefill_moe_plan(rows, down):
    make_plan, run = musa_ops(
        "fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan"
    )
    pytest.importorskip("triton.experimental.tle.language")
    width = INNER if down else HIDDEN
    count = rows * TOP_K if down else rows
    device = torch.device("musa")
    weight, weight_scale, _ = sparse_projection(width, device)
    activation = torch.randn(
        (count, width), dtype=torch.bfloat16, device=device
    )
    if down:
        scale = None
    else:
        activation = activation.to(FP8)
        scale = torch.full((count, width // GROUP), 0.125, device=device)
    ids, probabilities = (x.to(device) for x in routing(rows))
    out = torch.empty(
        (rows * TOP_K, HIDDEN), dtype=torch.bfloat16, device=device
    )
    plan, workspace = make_plan(
        activation,
        weight,
        scale,
        weight_scale,
        ids,
        probabilities,
        top_k=1 if down else TOP_K,
        mul_routed_weight=down,
    )

    def forward():
        run(plan, activation, scale, ids, probabilities, out)

    label = "down_with_quant_pack" if down else "gate_up"
    measure(
        rows,
        {label: forward},
        graph=True,
        metadata={"workspace_bytes": workspace.allocated_bytes},
    )

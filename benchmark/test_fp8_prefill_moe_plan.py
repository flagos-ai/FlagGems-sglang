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
from tests._glm53_fp8_moe import (
    EXPERTS,
    FP8,
    GROUP,
    HIDDEN,
    INNER,
    TOP_K,
    musa_ops,
    routing,
)

from ._glm53_fp8_moe import (
    bind_candidate,
    case_plan,
    expert_routes,
    graph_benchmark,
)
from .cases import single_input_builder


def _inputs(shape, dtype, device):
    rows, down = shape
    width = INNER if down else HIDDEN
    top_k = 1 if down else TOP_K
    count = rows * TOP_K if down else rows
    gen = torch.Generator(device=device).manual_seed(136)
    weight = torch.randn(
        (EXPERTS, HIDDEN, width), dtype=dtype, device=device, generator=gen
    ).to(FP8)
    scale_w = (
        torch.rand(
            (EXPERTS, HIDDEN // GROUP, width // GROUP),
            device=device,
            generator=gen,
        )
        .mul_(0.0625)
        .add_(0.0078125)
    )
    x = torch.randn((count, width), dtype=dtype, device=device, generator=gen)
    scale = (
        None
        if down
        else torch.full((count, width // GROUP), 0.125, device=device)
    )
    if not down:
        x = x.to(FP8)
    ids, probabilities = routing(rows)
    routes = expert_routes(ids, EXPERTS, device)
    ids, probabilities = ids.to(device), probabilities.to(device)
    yield x, scale, weight, scale_w, ids, probabilities, (
        routes,
        top_k,
        bool(down),
    )


def _reference(x, scale, weight, scale_w, ids, probabilities, info):
    routes, top_k, _ = info
    return get_reference("fp8_prefill_moe_plan")(
        x, scale, weight, scale_w, routes, top_k, probabilities
    )


def _candidate():
    make, run = musa_ops("fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan")
    pytest.importorskip("triton.experimental.tle.language")
    bound = None

    def call(x, scale, weight, scale_w, ids, probabilities, info):
        nonlocal bound
        _, top_k, down = info
        if bound is None or bound[0] is not x:
            result = make(
                x,
                weight,
                scale,
                scale_w,
                ids,
                probabilities,
                top_k=top_k,
                mul_routed_weight=down,
            )
            if result is None:
                raise RuntimeError(
                    "Projection Graph plan unsupported for selected workload"
                )
            plan, _ = result
            out = torch.empty(
                (ids.numel(), HIDDEN), dtype=torch.bfloat16, device=x.device
            )
            bound = x, plan, out
        _, plan, out = bound
        run(plan, x, scale, ids, probabilities, out)
        return out

    return call


@pytest.mark.fp8_prefill_moe_plan
def test_perf_fp8_prefill_moe_plan():
    bench = graph_benchmark(
        op_name="fp8_prefill_moe_plan",
        torch_op=_reference,
        case_fn=case_plan,
        build_inputs_fn=single_input_builder(_inputs),
        dtypes=[torch.bfloat16],
        shapes=[(512, 0), (1024, 1), (4096, 0), (4096, 1)],
        more_shapes=[(1024, 0), (2048, 0), (2048, 1)],
        shape_desc="rows, down",
    )
    if bind_candidate():
        bench.set_gems(_candidate())
    bench.run()

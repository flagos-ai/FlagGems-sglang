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

"""Same-semantics PyTorch baseline, without patching SGLang's runtime config.

Stock SGLang v0.5.23 does not support clamped SwiGLU on MUSA and cannot
serve as the baseline for this clamped expert layer.
"""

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
)

from ._glm53_fp8_moe import bind_candidate, case_plan, expert_routes
from .cases import single_input_builder
from .op_benchmark import OpBenchmark


def _inputs(shape, dtype, device):
    (rows,) = shape
    generator = torch.Generator(device=device).manual_seed(136)

    def randn(size):
        return torch.randn(
            size, dtype=dtype, device=device, generator=generator
        ).to(FP8)

    def scale(size):
        return (
            torch.rand(size, device=device, generator=generator)
            .mul_(0.071)
            .add_(0.005)
        )

    up = randn((EXPERTS, HIDDEN, HIDDEN))
    down = randn((EXPERTS, HIDDEN, INNER))
    up_scale = scale((EXPERTS, HIDDEN // GROUP, HIDDEN // GROUP))
    down_scale = scale((EXPERTS, HIDDEN // GROUP, INNER // GROUP))
    activation = randn((rows, HIDDEN))
    a_scale = torch.full((rows, HIDDEN // GROUP), 0.0625, device=device)
    slot = torch.arange(TOP_K, dtype=torch.int32)
    offset = torch.randint(
        288,
        (rows, 1),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(136),
    )
    route = (offset + slot * 37) % 288
    ids = torch.where(route < EXPERTS, route, -1).contiguous()
    routes = expert_routes(ids, EXPERTS, device)
    weights = torch.rand(
        (rows, TOP_K), device=device, generator=generator
    ).softmax(dim=-1)
    yield activation, up, down, a_scale, up_scale, down_scale, ids.to(
        device
    ), weights, routes


def _reference(x, up, down, scale, up_scale, down_scale, ids, weights, routes):
    return get_reference("fp8_eager_prefill_moe")(
        x, up, down, scale, up_scale, down_scale, weights, routes, 2.5
    )


def _candidate():
    make_workspace, op = musa_ops(
        "make_fp8_eager_prefill_moe_workspace", "fp8_eager_prefill_moe"
    )
    bound = None

    def call(x, up, down, scale, up_scale, down_scale, ids, weights, routes):
        nonlocal bound
        if bound is None or bound[0] is not x:
            workspace = make_workspace(x.device, x.shape[0])
            if workspace is None:
                pytest.skip(
                    "Requires FlagTree MP31 TME and FP8 downcast support"
                )
            out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
            bound = x, workspace, out
        _, workspace, out = bound
        return op(
            x,
            up,
            down,
            scale,
            up_scale,
            down_scale,
            ids,
            weights,
            out,
            routed_scaling_factor=2.5,
            workspace=workspace,
        )

    return call


@pytest.mark.fp8_eager_prefill_moe
def test_perf_fp8_eager_prefill_moe():
    bench = OpBenchmark(
        op_name="fp8_eager_prefill_moe",
        torch_op=_reference,
        case_fn=case_plan,
        build_inputs_fn=single_input_builder(_inputs),
        dtypes=[torch.bfloat16],
        shapes=[(1024,), (4096,)],
        more_shapes=[(16384,), (32768,), (65536,)],
        shape_desc="rows",
    )
    if bind_candidate():
        bench.set_gems(_candidate())
    bench.run()

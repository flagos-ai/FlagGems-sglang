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
from tests._glm53_fp8_moe import musa_ops

from ._glm53_fp8_moe import bind_candidate, case_plan, graph_benchmark
from .cases import single_input_builder


def _inputs(shape, dtype, device):
    (rows,) = shape
    generator = torch.Generator(device=device).manual_seed(136)
    yield (
        torch.rand((rows, 288), device=device, generator=generator),
        torch.rand((288,), device=device, generator=generator) * 0.125,
    )


@pytest.mark.moe_topk_from_sigmoid_scores
def test_perf_moe_topk_from_sigmoid_scores():
    bench = graph_benchmark(
        op_name="moe_topk_from_sigmoid_scores",
        torch_op=get_reference("moe_topk_from_sigmoid_scores"),
        case_fn=case_plan,
        build_inputs_fn=single_input_builder(_inputs),
        dtypes=[torch.float32],
        shapes=[(1,), (40,), (4096,)],
        shape_desc="rows",
    )
    if bind_candidate():
        bench.set_gems(musa_ops("moe_topk_from_sigmoid_scores")[0])
    bench.run()

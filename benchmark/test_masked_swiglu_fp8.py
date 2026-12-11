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
    experts, tokens, hidden = shape
    generator = torch.Generator(device=device).manual_seed(136)
    data = torch.randn(
        (experts, tokens, 2 * hidden),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    status = torch.empty(1, dtype=torch.int32, device=device)
    yield data, torch.full(
        (experts,), tokens, dtype=torch.int32, device=device
    ), {"swiglu_limit": 10.0, "validation_status": status}


def _reference(data, active, *, swiglu_limit, validation_status):
    return get_reference("masked_swiglu_fp8")(
        data, active, swiglu_limit=swiglu_limit
    )


@pytest.mark.masked_swiglu_fp8
def test_perf_masked_swiglu_fp8():
    bench = graph_benchmark(
        op_name="masked_swiglu_fp8",
        torch_op=_reference,
        case_fn=case_plan,
        build_inputs_fn=single_input_builder(_inputs),
        dtypes=[torch.bfloat16],
        shapes=[(36, 64, 2048), (36, 320, 2048)],
        shape_desc="experts, tokens, hidden",
    )
    if bind_candidate():
        bench.set_gems(musa_ops("masked_swiglu_fp8")[0])
    bench.run()

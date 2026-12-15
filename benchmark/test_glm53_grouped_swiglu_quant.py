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

import flaggems_sglang
from flaggems_sglang.reference import get_reference

from .attri_util import GLM53_GROUPED_SWIGLU_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_grouped_swiglu_quant"


def _input_fn(shape, cur_dtype, device):
    capacity, active, width = shape
    x = torch.randn((capacity, 2 * width), dtype=cur_dtype, device=device)
    yield dict(
        x=x,
        group_list=torch.tensor([active, 0], device=device, dtype=torch.int32),
        group_list_type=1,
        do_limit=True,
    )


@pytest.mark.glm53_grouped_swiglu_quant
def test_perf_glm53_grouped_swiglu_quant():
    if flaggems_sglang.vendor_name != "ascend":
        pytest.skip("Ascend operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=GLM53_GROUPED_SWIGLU_SHAPES,
        shape_desc="capacity, active_rows, hidden",
    )
    bench.set_gems(flaggems_sglang.get_op(OP))
    bench.run()

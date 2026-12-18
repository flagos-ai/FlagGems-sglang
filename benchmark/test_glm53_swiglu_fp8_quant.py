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

from .attri_util import SWIGLU_ROUTE_FP8_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_swiglu_fp8_quant"


def _input_fn(shape, cur_dtype, device):

    rows, active = shape
    values = torch.randn((rows, 4096), dtype=cur_dtype, device=device)
    ids = torch.full((rows,), -1, dtype=torch.int32, device=device)
    ids[:active].fill_(0)
    yield dict(gate_up=values, expert_ids=ids)


@pytest.mark.glm53_swiglu_fp8_quant
def test_perf_glm53_swiglu_fp8_quant():
    if flaggems_sglang.vendor_name not in ("hygon", "enflame"):
        pytest.skip("hygon operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SWIGLU_ROUTE_FP8_SHAPES,
        shape_desc="capacity, local_rows",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

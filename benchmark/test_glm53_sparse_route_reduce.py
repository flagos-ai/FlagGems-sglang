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

from .attri_util import SPARSE_EP_REDUCE_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_sparse_route_reduce"


def _input_fn(shape, cur_dtype, device):

    rows, active = shape
    routes = torch.randn((rows, 8, 4096), dtype=cur_dtype, device=device)
    ids = torch.full((rows, 8), -1, dtype=torch.int32, device=device)
    ids[:, :active].fill_(0)
    yield dict(
        routes=routes,
        local_ids=ids,
        output=torch.empty((rows, 4096), dtype=cur_dtype, device=device),
    )


@pytest.mark.glm53_sparse_route_reduce
def test_perf_glm53_sparse_route_reduce():
    if flaggems_sglang.vendor_name != "hygon":
        pytest.skip("hygon operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SPARSE_EP_REDUCE_SHAPES,
        shape_desc="rows, local_routes",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

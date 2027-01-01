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

from .attri_util import MHC_POST_PROJECTION_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_mhc_post_projection"


def _input_fn(shape, cur_dtype, device):

    (rows,) = shape
    yield dict(
        x=torch.randn((rows, 4096), dtype=cur_dtype, device=device),
        residual=torch.randn((rows, 4, 4096), dtype=cur_dtype, device=device),
        post=torch.rand((rows, 4), device=device),
        comb=torch.rand((rows, 4, 4), device=device),
        weight=torch.randn((24, 16384), device=device) * 0.01,
    )


@pytest.mark.glm53_mhc_post_projection
def test_perf_glm53_mhc_post_projection():
    if flaggems_sglang.vendor_name != "hygon":
        pytest.skip("hygon operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=MHC_POST_PROJECTION_SHAPES,
        shape_desc="rows",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

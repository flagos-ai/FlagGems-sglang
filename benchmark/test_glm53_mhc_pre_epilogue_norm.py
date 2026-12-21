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

from .attri_util import MHC_PRE_EPILOGUE_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_mhc_pre_epilogue_norm"


def _input_fn(shape, cur_dtype, device):

    (rows,) = shape
    yield dict(
        x=torch.randn((rows, 16384), dtype=cur_dtype, device=device),
        projection=torch.randn((rows, 24), device=device),
        scale=torch.ones(3, device=device),
        base=torch.zeros(24, device=device),
        norm=torch.ones(4096, dtype=cur_dtype, device=device),
        rms_eps=1e-6,
        norm_eps=1e-5,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )


@pytest.mark.glm53_mhc_pre_epilogue_norm
def test_perf_glm53_mhc_pre_epilogue_norm():
    if flaggems_sglang.vendor_name not in ("ascend", "enflame"):
        pytest.skip("ascend or enflame operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=MHC_PRE_EPILOGUE_SHAPES,
        shape_desc="rows",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

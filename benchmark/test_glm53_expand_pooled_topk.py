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

from .attri_util import POOL_EXPANSION_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_expand_pooled_topk"


def _input_fn(shape, cur_dtype, device):

    (rows,) = shape
    pooled = torch.arange(512, dtype=torch.int32, device=device).repeat(
        rows, 1
    )
    lengths = torch.full((rows,), 8195, dtype=torch.int32, device=device)
    yield dict(pooled=pooled, lengths=lengths, active_rows=rows)


@pytest.mark.glm53_expand_pooled_topk
def test_perf_glm53_expand_pooled_topk():
    if flaggems_sglang.vendor_name != "ascend":
        pytest.skip("ascend operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.int32],
        shapes=POOL_EXPANSION_SHAPES,
        shape_desc="rows",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

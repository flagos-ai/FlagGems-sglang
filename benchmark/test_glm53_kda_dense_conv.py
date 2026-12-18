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

from .attri_util import DENSE_KDA_CONV_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_kda_dense_conv"


def _input_fn(shape, cur_dtype, device):

    tokens, channels = shape
    x = torch.randn((tokens, channels), dtype=cur_dtype, device=device)
    w = torch.randn((channels, 4), dtype=cur_dtype, device=device)
    state = torch.zeros((2, channels, 3), dtype=cur_dtype, device=device)
    yield dict(
        x=x,
        weight=w,
        bias=None,
        conv_states=state,
        has_initial_state=torch.zeros(1, dtype=torch.bool, device=device),
        cache_indices=torch.zeros(1, dtype=torch.int32, device=device),
    )


@pytest.mark.glm53_kda_dense_conv
def test_perf_glm53_kda_dense_conv():
    if flaggems_sglang.vendor_name != "ascend":
        pytest.skip("ascend operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=DENSE_KDA_CONV_SHAPES,
        shape_desc="tokens, channels",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

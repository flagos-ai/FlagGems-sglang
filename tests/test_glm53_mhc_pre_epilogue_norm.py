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

from . import conftest as cfg

OP = "glm53_mhc_pre_epilogue_norm"
pytestmark = [
    pytest.mark.glm53_mhc_pre_epilogue_norm,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "ascend"
        and flaggems_sglang.vendor_name != "enflame",
        reason="ascend or enflame operator",
    ),
]


@pytest.mark.parametrize("rows,iters", [(1, 1), (7, 5), (32, 20), (128, 20)])
def test_mhc_pre(rows, iters):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(rows, 16384, generator=g).bfloat16()
    inputs = (
        x,
        torch.randn(rows, 24, generator=g),
        torch.rand(3, generator=g),
        torch.randn(24, generator=g),
        torch.randn(4096, generator=g).bfloat16(),
    )
    kwargs = dict(
        rms_eps=1e-6, hc_eps=1e-5, norm_eps=1e-4, sinkhorn_iters=iters
    )
    actual = flaggems_sglang.get_op(OP)(
        *(arg.to(cfg.device) for arg in inputs), **kwargs
    )
    expected = get_reference(OP)(*inputs, **kwargs)
    torch.testing.assert_close(
        actual[0].cpu(), expected[0], rtol=0.009, atol=0.016
    )
    for observed, wanted in zip(actual[1:], expected[1:]):
        torch.testing.assert_close(
            observed.cpu(), wanted, rtol=1e-4, atol=1e-5
        )

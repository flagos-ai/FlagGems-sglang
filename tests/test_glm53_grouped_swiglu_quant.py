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

OP = "glm53_grouped_swiglu_quant"
pytestmark = [
    pytest.mark.glm53_grouped_swiglu_quant,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "ascend", reason="Ascend operator"
    ),
]


@pytest.mark.parametrize("active", [0, 7, 32])
@pytest.mark.parametrize(
    "group_type,dtype", [(0, torch.int64), (1, torch.int32)]
)
@pytest.mark.parametrize("quantize,clamp", [(False, False), (True, True)])
def test_grouped_swiglu(active, group_type, dtype, quantize, clamp):
    x = torch.randn((32, 384), device=cfg.device, dtype=torch.bfloat16) * 5
    x[0] = 0
    counts = (0, active // 2, 0, active - active // 2)
    groups = torch.tensor(counts, device=cfg.device, dtype=dtype)
    if group_type == 0:
        groups = groups.cumsum(0).to(dtype)
    actual, scales = flaggems_sglang.glm53_grouped_swiglu_quant(
        x, groups, group_type, quantize, clamp, 3.0
    )
    expected, expected_scales = get_reference(OP)(
        x, groups, group_type, quantize, clamp, 3.0
    )
    assert actual.shape == (32, 192)
    assert scales.shape == (32,)
    if quantize:
        assert actual.dtype == torch.int8
        torch.testing.assert_close(
            actual[:active], expected[:active], atol=1, rtol=0
        )
        torch.testing.assert_close(
            scales[:active], expected_scales[:active], atol=2e-6, rtol=2e-5
        )
    else:
        torch.testing.assert_close(
            actual[:active], expected[:active], atol=0.01, rtol=0.008
        )


def test_grouped_swiglu_replays_updated_groups():
    x = torch.ones((32, 256), device=cfg.device, dtype=torch.bfloat16)
    groups = torch.tensor([7, 0], device=cfg.device, dtype=torch.int32)
    op = flaggems_sglang.glm53_grouped_swiglu_quant
    op(x, groups, 1)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out, scales = op(x, groups, 1)
    x.mul_(-2)
    groups.fill_(10)
    graph.replay()
    expected, expected_scales = get_reference(OP)(x, groups, 1)
    torch.testing.assert_close(out[:20], expected[:20], atol=0, rtol=0)
    torch.testing.assert_close(
        scales[:20], expected_scales[:20], atol=2e-6, rtol=2e-5
    )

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

OP = "glm53_kda_verify"
pytestmark = [
    pytest.mark.glm53_kda_verify,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "ascend", reason="ascend operator"
    ),
]


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("edges", [(0, 4, 8, 12), (0, 1, 1, 5)])
def test_checkpoints(heads, edges):
    tokens, rows = edges[-1], len(edges) - 1
    g = torch.Generator().manual_seed(2)
    q, k, v, a = [
        torch.randn(tokens, heads, 128, generator=g).bfloat16() * 0.25
        for _ in range(4)
    ]
    beta = torch.randn(tokens, heads, generator=g).bfloat16()
    alog, bias = torch.zeros(heads), torch.zeros(heads, 128)
    source = torch.randn(4, heads, 128, 128, generator=g) * 0.1
    src, dst = torch.tensor([0, 2, -1]), torch.tensor([2, 1, -1])
    scratch = torch.full((4, 4, heads, 128, 128), 0.125)
    args = (
        alog,
        bias,
        q,
        k,
        v,
        a,
        beta,
        source,
        src,
        torch.tensor(edges),
        scratch,
        dst,
    )
    device_args = [p.to(cfg.device) for p in args]
    actual = flaggems_sglang.get_op(OP)(*device_args, -5.0)
    expected = get_reference(OP)(*args, -5.0)
    torch.testing.assert_close(actual.cpu(), expected, atol=0.0005, rtol=0.015)
    torch.testing.assert_close(
        device_args[10].cpu(), scratch, atol=5e-6, rtol=2e-4
    )
    torch.testing.assert_close(device_args[7].cpu(), source, atol=0, rtol=0)
    assert rows == 3

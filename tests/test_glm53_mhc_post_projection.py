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

OP = "glm53_mhc_post_projection"
pytestmark = [
    pytest.mark.glm53_mhc_post_projection,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "hygon", reason="hygon operator"
    ),
]


@pytest.mark.parametrize("rows", [0, 1, 17, 32])
def test_mhc_projection(rows):
    g = torch.Generator().manual_seed(11)
    x = torch.randn(rows, 4096, generator=g).bfloat16()
    residual = torch.randn(rows, 4, 4096, generator=g).bfloat16()
    # Binary-exact gates exercise BF16 ties without a reference FMA ambiguity.
    post = torch.full((rows, 4), 0.5)
    comb = torch.full((rows, 4, 4), 0.25)
    w = torch.randn(24, 16384, generator=g) * 0.01
    args = (x, residual, post, comb, w)
    actual = flaggems_sglang.get_op(OP)(*(arg.to(cfg.device) for arg in args))
    expected = get_reference(OP)(*args)
    torch.testing.assert_close(actual[0].cpu(), expected[0], atol=0, rtol=0)
    torch.testing.assert_close(
        actual[1].cpu(), expected[1], atol=5e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        actual[2].cpu(), expected[2], atol=1e-2, rtol=1e-5
    )


def test_projection_graph():
    rows = 5
    x = torch.ones((rows, 4096), device=cfg.device, dtype=torch.bfloat16)
    residual = torch.ones((rows, 4, 4096), device=cfg.device, dtype=x.dtype)
    post = torch.full((rows, 4), 0.5, device=cfg.device)
    comb = torch.full((rows, 4, 4), 0.25, device=cfg.device)
    w = torch.full((24, 16384), 1 / 128, device=cfg.device)
    args = (x, residual, post, comb, w)
    op = flaggems_sglang.get_op(OP)
    op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = op(*args)
    x.neg_()
    w.mul_(2)
    graph.replay()
    expected = get_reference(OP)(*(arg.cpu() for arg in args))
    for out, target in zip(actual, expected):
        torch.testing.assert_close(out.cpu(), target, atol=0, rtol=0)

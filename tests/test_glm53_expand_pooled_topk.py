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

OP = "glm53_expand_pooled_topk"
pytestmark = [
    pytest.mark.glm53_expand_pooled_topk,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "ascend", reason="ascend operator"
    ),
]


@pytest.mark.parametrize("rows,active", [(0, 0), (4, 0), (7, 5), (8, 8)])
def test_expand(rows, active):
    length = torch.arange(rows, dtype=torch.int32) * 257
    pooled = torch.arange(512, dtype=torch.int32).repeat(rows, 1)
    pooled[:, ::5] = -1
    actual = flaggems_sglang.get_op(OP)(
        pooled.to(cfg.device), length.to(cfg.device), active
    )
    expected = get_reference(OP)(pooled, length, active)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


def test_expand_graph():
    length = torch.full((4,), 2051, dtype=torch.int32, device=cfg.device)
    indices = torch.arange(512, dtype=torch.int32, device=cfg.device).repeat(
        4, 1
    )
    op = flaggems_sglang.get_op(OP)
    op(indices, length, 3)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = op(indices, length, 3)
    indices[:, :17].fill_(-1)
    length.fill_(516)
    graph.replay()
    expected = get_reference(OP)(indices.cpu(), length.cpu(), 3)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)

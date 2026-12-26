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

OP = "glm53_kda_dense_conv"
pytestmark = [
    pytest.mark.glm53_kda_dense_conv,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "ascend", reason="ascend operator"
    ),
]


@pytest.mark.parametrize(
    "tokens,warm", [(3, False), (5, True), (35, False), (65, True)]
)
def test_dense_conv(tokens, warm):
    channels = 192
    g = torch.Generator().manual_seed(13)
    x = torch.randn((tokens, channels), generator=g).bfloat16()
    w = torch.randn((channels, 4), generator=g).bfloat16()
    b = torch.randn(channels, generator=g).bfloat16() if warm else None
    state = torch.randn((3, channels, 3), generator=g).bfloat16()
    history, slot = torch.tensor([warm]), torch.tensor([1])
    gpu_state = state.to(cfg.device)
    actual = flaggems_sglang.get_op(OP)(
        x.to(cfg.device),
        w.to(cfg.device),
        b.to(cfg.device) if warm else None,
        gpu_state,
        history.to(cfg.device),
        slot.to(cfg.device),
    )
    expected = get_reference(OP)(x, w, b, state, history, slot)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=8e-3)
    torch.testing.assert_close(gpu_state.cpu(), state, atol=0, rtol=0)


def test_dense_conv_graph():
    x = torch.full((5, 64), 0.5, dtype=torch.bfloat16, device=cfg.device)
    w = torch.ones((64, 4), dtype=torch.bfloat16, device=cfg.device)
    state = torch.zeros((2, 64, 3), dtype=x.dtype, device=cfg.device)
    history = torch.zeros(1, dtype=torch.bool, device=cfg.device)
    slot = torch.zeros(1, dtype=torch.int32, device=cfg.device)
    op = flaggems_sglang.get_op(OP)
    op(x, w, None, state, history, slot)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = op(x, w, None, state, history, slot)
    x.fill_(0.75)
    state.fill_(0.25)
    slot.fill_(1)
    history.fill_(True)
    ref_state = state.cpu()
    expected = get_reference(OP)(
        x.cpu(), w.cpu(), None, ref_state, history.cpu(), slot.cpu()
    )
    graph.replay()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=8e-3)
    torch.testing.assert_close(state.cpu(), ref_state, atol=0, rtol=0)

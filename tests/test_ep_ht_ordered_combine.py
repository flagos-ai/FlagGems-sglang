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

OP = "ep_ht_ordered_combine"
pytestmark = pytest.mark.skipif(
    flaggems_sglang.vendor_name != "mthreads", reason="MThreads operator"
)


@pytest.mark.parametrize(
    ("peers", "capacity", "rows", "hidden"),
    [(8, 13, 17, 521), (16, 35, 23, 6144), (4, 0, 6, 7), (4, 23, 0, 7)],
)
def test_ep_ht_ordered_combine(peers, capacity, rows, hidden):
    device = flaggems_sglang.device
    generator = torch.Generator().manual_seed(1234)
    partials_cpu = torch.randn(
        (peers, capacity, hidden), generator=generator, dtype=torch.float32
    ).bfloat16()
    slots_cpu = torch.randint(
        -2, capacity + 2, (peers, rows), generator=generator, dtype=torch.int32
    )
    if rows:
        slots_cpu[:, 0] = -1
    op = flaggems_sglang.get_op(OP)
    assert op is not None
    assert "._mthreads." in op.__module__
    expected = get_reference(OP)(partials_cpu, slots_cpu)
    actual = op(partials_cpu.to(device), slots_cpu.to(device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_ep_ht_ordered_combine_changed_inputs_graph():
    device = flaggems_sglang.device
    # FP32 gives different results if peers 1 and 2 are accumulated out of order.
    original = torch.tensor([2**30, -(2**30), 1.0], dtype=torch.bfloat16)
    partials_cpu = original[:, None, None].repeat(1, 2, 65)
    slots_cpu = torch.tensor([[0, -1], [0, -1], [0, 1]], dtype=torch.int32)
    partials = partials_cpu.to(device)
    slots = slots_cpu.to(device)
    op = flaggems_sglang.get_op(OP)
    out = torch.empty((2, 65), dtype=torch.bfloat16, device=device)
    warm = torch.musa.Stream()
    warm.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(warm):
        op(partials, slots, out=out)
    torch.musa.current_stream().wait_stream(warm)

    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        result = op(partials, slots, out=out)
    assert result is out

    reference = get_reference(OP)
    for frame in range(3):
        partials_cpu[2].fill_(frame + 1)
        slots_cpu[2, 0] = frame % 2
        slots_cpu[1, 1] = frame - 1
        partials.copy_(partials_cpu)
        slots.copy_(slots_cpu)
        graph.replay()
        expected = reference(partials_cpu, slots_cpu)
        assert expected[0, 0].item() == frame + 1
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

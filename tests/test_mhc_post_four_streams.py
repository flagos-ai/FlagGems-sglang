# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

pytestmark = [
    pytest.mark.mhc_post_four_streams,
    pytest.mark.skipif(
        gems.device != "musa", reason="MUSA mHC implementation"
    ),
]


def _inputs(rows, hidden, device="cpu"):
    rng = torch.Generator().manual_seed(152)
    shapes = ((rows, hidden), (rows, 4, hidden), (rows, 4, 1), (rows, 4, 4))
    return tuple(
        torch.randn(shape, generator=rng).to(
            device=device, dtype=torch.bfloat16 if idx < 2 else torch.float32
        )
        for idx, shape in enumerate(shapes)
    )


@pytest.mark.parametrize(
    "rows,hidden", [(0, 4096), (1, 129), (65, 4096), (4097, 4096)]
)
def test_four_stream_mhc_post(rows, hidden):
    source = _inputs(rows, hidden)
    op = gems.get_op("mhc_post_four_streams")
    expected = get_reference("mhc_post_four_streams")(*source)
    actual = op(*(t.to("musa") for t in source))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_mhc_post_changed_inputs_graph():
    source = _inputs(67, 4096)
    inputs = tuple(t.to("musa") for t in source)
    op = gems.get_op("mhc_post_four_streams")
    op(*inputs)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out = op(*inputs)
    for factor in (0.5, -0.75):
        changed = tuple(t * factor for t in source)
        for dest, data in zip(inputs, changed):
            dest.copy_(data)
        out.fill_(91)
        graph.replay()
        expected = get_reference("mhc_post_four_streams")(*changed)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

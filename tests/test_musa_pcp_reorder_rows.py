# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

pytestmark = [
    pytest.mark.pcp_reorder_rows,
    pytest.mark.skipif(gems.device != "musa", reason="MUSA operator"),
]


@pytest.mark.parametrize("indexed", (True, False))
def test_pcp_layout_changed_input_graph(indexed):
    rows, physical, partitions, width = 23, 32, 8, 129
    op = gems.get_op("pcp_reorder_rows")
    x = torch.empty(rows, width * 2, device="musa", dtype=torch.bfloat16)[
        :, ::2
    ]
    index = (
        torch.empty(rows * 2, device="musa", dtype=torch.int64)[::2]
        if indexed
        else None
    )
    original_map = (
        torch.arange(physical).view(partitions, -1).t().flatten()[:rows]
    )
    if indexed:
        index.copy_(original_map)
    x.zero_()

    def forward():
        packed = op(x, physical, partitions, index, reverse=True)
        return packed, op(packed, rows, partitions, index)

    forward()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        packed, restored = forward()
    rng = torch.Generator().manual_seed(19)
    for shift in (17, 53):
        values = (torch.randn(rows, width, generator=rng) * shift).to(
            torch.bfloat16
        )
        mapping = (
            original_map if not indexed else (original_map + shift) % physical
        )
        x.copy_(values)
        if indexed:
            index.copy_(mapping)
        packed.fill_(733)
        restored.fill_(619)
        graph.replay()
        ref = get_reference("pcp_reorder_rows")
        whole = ref(
            values,
            physical,
            partitions,
            mapping if indexed else None,
            reverse=True,
        )
        torch.testing.assert_close(packed.cpu(), whole, rtol=0, atol=0)
        torch.testing.assert_close(restored.cpu(), values, rtol=0, atol=0)


def test_pcp_reorder_crosses_int32_element_offset():
    width, stride = 19360, 131072
    if torch.musa.mem_get_info()[0] < 7 * 1024**3:
        pytest.skip(
            "requires 7 GiB free for the large-stride boundary fixture"
        )
    source = torch.empty(
        (width - 1) * stride + 1, device="musa", dtype=torch.bfloat16
    )
    strided = source[::stride].view(1, width)
    values = (
        torch.arange(width, dtype=torch.int32)
        .remainder(251)
        .to(torch.bfloat16)[None]
    )
    values[0, 16383:16385] = torch.tensor([11, 23], dtype=torch.bfloat16)
    strided.copy_(values)
    actual = gems.get_op("pcp_reorder_rows")(strided, 1, 1)
    expected = get_reference("pcp_reorder_rows")(values, 1, 1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

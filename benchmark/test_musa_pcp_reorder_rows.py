# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems

from .op_benchmark import OpBenchmark

pytestmark = pytest.mark.pcp_reorder_rows


def _inputs(shape, dtype, device):
    rows, width = shape
    physical = ((rows + 7) // 8) * 8
    mapping = (
        torch.arange(physical, device=device)
        .reshape(8, -1)
        .t()
        .flatten()[:rows]
    )
    x = torch.randn((rows, width), dtype=dtype, device=device)
    yield (x, physical, 8, mapping)


def _stock(x, output_rows, partitions, gather_index, *, reverse=True):
    result = x.new_zeros((output_rows, x.shape[1]))
    return result.index_copy_(0, gather_index, x)


@pytest.mark.skipif(gems.device != "musa", reason="MUSA operator")
def test_perf_musa_pcp_reorder_rows():
    bench = OpBenchmark(
        op_name="pcp_reorder_rows",
        torch_op=_stock,
        input_fn=_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(rows, 4096) for rows in (1023, 4097, 16384, 24577)],
        shape_desc="logical rows, hidden",
    )
    bench.set_gems(
        lambda *args: gems.get_op("pcp_reorder_rows")(*args, reverse=True)
    )
    bench.run()

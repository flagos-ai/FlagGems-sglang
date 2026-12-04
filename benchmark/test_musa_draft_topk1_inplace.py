# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems

from .op_benchmark import OpBenchmark

pytestmark = pytest.mark.draft_topk1_inplace


def _inputs(shape, dtype, device):
    yield (
        torch.randn(shape, dtype=dtype, device=device),
        torch.arange(shape[0], dtype=torch.int64, device=device),
    )


def _native(logits, positions):
    selected = torch.argmax(logits, dim=-1, keepdim=True)
    positions.add_(1)
    return torch.ones_like(selected, dtype=torch.float32), selected


@pytest.mark.skipif(gems.device != "musa", reason="MUSA operator")
def test_perf_musa_draft_topk1_inplace():
    benchmark = OpBenchmark(
        op_name="draft_topk1_inplace",
        torch_op=_native,
        input_fn=_inputs,
        dtypes=[torch.bfloat16],
        shapes=[
            (rows, width)
            for rows in (1, 4, 8, 64)
            for width in (19360, 155648)
        ],
        shape_desc="rows, vocabulary",
        timing_reset_args=(1,),
    )
    benchmark.set_gems_from_module(gems)
    benchmark.run()

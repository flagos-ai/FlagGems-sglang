# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference

from .op_benchmark import OpBenchmark


def make_inputs(rows, cur_dtype, device):
    logits = torch.randn((rows, 512), device=device, dtype=cur_dtype)
    return (logits, 10, True)


def _input_fn(shape, cur_dtype, device):
    yield make_inputs(shape[0], cur_dtype, device)


@pytest.mark.qwen4_moe_topk_softmax
def test_perf_qwen4_moe_topk_softmax():
    bench = OpBenchmark(
        op_name="qwen4_moe_topk_softmax",
        torch_op=get_reference("qwen4_moe_topk_softmax"),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=[(n,) for n in (1, 16, 64, 1024)],
        more_shapes=[(4096,), (16384,)],
        shape_desc="rows",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

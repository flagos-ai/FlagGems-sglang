# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

from .op_benchmark import OpBenchmark

NAME = "per_token_group_quant_fp8_row_major"


def _inputs(shape, dtype, device):
    rng = torch.Generator(device=device).manual_seed(358)
    yield (torch.randn(shape, dtype=dtype, device=device, generator=rng),)


@pytest.mark.per_token_group_quant_fp8_row_major
@pytest.mark.skipif(gems.device != "musa", reason="MUSA row quantization")
def test_perf_per_token_group_quant_fp8_row_major():
    bench = OpBenchmark(
        op_name=NAME,
        torch_op=get_reference(NAME),
        input_fn=_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(17, 4096), (257, 2048), (4097, 4096), (16384, 4096)],
        shape_desc="rows, hidden",
    )
    bench.set_gems_from_module(gems)
    bench.run()

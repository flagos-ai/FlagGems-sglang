# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

from .op_benchmark import OpBenchmark


def _inputs(shape, dtype, device):
    rows, hidden = shape
    rng = torch.Generator(device=device).manual_seed(152)
    yield (
        torch.randn((rows, hidden), dtype=dtype, device=device, generator=rng),
        torch.randn(
            (rows, 4, hidden), dtype=dtype, device=device, generator=rng
        ),
        torch.randn((rows, 4, 1), device=device, generator=rng),
        torch.randn((rows, 4, 4), device=device, generator=rng),
    )


@pytest.mark.mhc_post_four_streams
@pytest.mark.skipif(gems.device != "musa", reason="MUSA mHC implementation")
def test_perf_mhc_post_four_streams():
    bench = OpBenchmark(
        op_name="mhc_post_four_streams",
        torch_op=get_reference("mhc_post_four_streams"),
        input_fn=_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(1024, 4096), (4096, 4096), (16384, 4096), (24577, 4096)],
        shape_desc="rows, hidden",
    )
    bench.set_gems_from_module(gems)
    bench.run()

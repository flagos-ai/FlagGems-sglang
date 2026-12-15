# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference

from .op_benchmark import OpBenchmark


def _inputs(shape, dtype, device):
    rows, width = shape
    capacity = rows * 2
    values = torch.randn(
        (capacity, 1, width), device=device, dtype=torch.bfloat16
    )
    scales = torch.full((capacity, 1, width // 128), 0.125, device=device)
    cache = torch.cat(
        (
            values.to(torch.float8_e4m3fn).view(torch.uint8),
            scales.view(torch.uint8),
        ),
        dim=-1,
    ).view(torch.float8_e4m3fn)
    slots = torch.arange(rows, dtype=dtype, device=device) * 2
    yield cache, slots


@pytest.mark.dequantize_dsa_fa3_kv
@pytest.mark.skipif(
    flaggems_sglang.device != "musa", reason="MUSA packed KV kernel"
)
def test_perf_dequantize_dsa_fa3_kv():
    bench = OpBenchmark(
        op_name="dequantize_dsa_fa3_kv",
        torch_op=get_reference("dequantize_dsa_fa3_kv"),
        input_fn=_inputs,
        dtypes=[torch.int32],
        shapes=[(1024, 256), (4097, 512), (16384, 512), (65536, 512)],
        shape_desc="selected KV slots, NoPE width",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

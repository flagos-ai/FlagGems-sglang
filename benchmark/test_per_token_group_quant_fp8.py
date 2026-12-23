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

"""Benchmark for quantization/per_token_group_quant_fp8."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

SHAPES = [
    (m, k, 128) for m in (1, 8, 64, 512, 4096) for k in (2048, 4096, 8192)
]
MORE_SHAPES = [(7, 128, 128), (83, 512, 128), (3, 256, 64)]


def _input_fn(shape, cur_dtype, device):
    m, k, group_size = shape
    g = create_generator(device, seed=0)
    if flaggems_sglang.vendor_name == "enflame":
        # GCU rejects a CPU generator for device RNG; draw on CPU then move.
        x = (
            (
                torch.rand(
                    m, k, generator=g, device="cpu", dtype=torch.float32
                )
                * 2
                - 1
            )
            .to(cur_dtype)
            .to(device)
            .contiguous()
        )
    else:
        x = (
            (
                torch.rand(
                    m, k, generator=g, device=device, dtype=torch.float32
                )
                * 2
                - 1
            )
            .to(cur_dtype)
            .contiguous()
        )
    yield x, group_size


@pytest.mark.per_token_group_quant_fp8
def test_perf_per_token_group_quant_fp8():
    gems_op = flaggems_sglang.get_op("per_token_group_quant_fp8")
    if gems_op is None:
        pytest.skip(
            "quantization/per_token_group_quant_fp8 not implemented yet"
        )
    torch_op = get_reference("per_token_group_quant_fp8")
    if flaggems_sglang.vendor_name == "enflame":
        reference = torch_op

        def _cpu_reference(x, group_size):
            q, s = reference(x.cpu(), group_size)
            return q.to(x.device), s.to(x.device)

        torch_op = _cpu_reference
    bench = OpBenchmark(
        op_name="per_token_group_quant_fp8",
        torch_op=torch_op,
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="m, k, group_size",
    )
    bench.set_gems(gems_op)
    bench.run()

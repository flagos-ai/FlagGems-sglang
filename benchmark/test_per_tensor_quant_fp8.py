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

"""Benchmark for quantization/per_tensor_quant_fp8."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

SHAPES = [(m, k) for m in (1, 8, 64, 512, 4096) for k in (2048, 4096, 8192)]
MORE_SHAPES = [(1, 1024), (37, 4096), (512, 2048)]


def _input_fn(shape, cur_dtype, device):
    m, k = shape
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn rejects a CPU generator on device tensors.
        g = create_generator("cpu", seed=0)
        x = (
            torch.randn(m, k, device="cpu", generator=g)
            .to(device)
            .to(cur_dtype)
        )
    else:
        g = create_generator(device, seed=0)
        x = torch.randn(m, k, device=device, generator=g).to(cur_dtype)
    yield dict(
        input=x,
        # aclnnInplaceZero has no fp8e4m3fn kernel on Ascend; the op writes
        # every element, so empty is equivalent to zeros.
        output_q=torch.empty(m, k, dtype=torch.float8_e4m3fn, device=device),
        output_s=torch.zeros(1, dtype=torch.float32, device=device),
        is_static=False,
    )


@pytest.mark.per_tensor_quant_fp8
def test_perf_per_tensor_quant_fp8():
    gems_op = flaggems_sglang.get_op("per_tensor_quant_fp8")
    if gems_op is None:
        pytest.skip("quantization/per_tensor_quant_fp8 not implemented yet")
    bench = OpBenchmark(
        op_name="per_tensor_quant_fp8",
        torch_op=get_reference("per_tensor_quant_fp8"),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="m, k",
    )
    bench.set_gems(gems_op)
    bench.run()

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

"""Benchmark for moe/silu_mul_static_tensorwise_quant."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

# (num_tokens, intermediate) — the scale is supplied, not computed.
SHAPES = [(t, 2048) for t in (1, 8, 64, 512, 4096)]
MORE_SHAPES = [(31, 2048), (512, 1024), (2048, 4096)]


def _input_fn(shape, cur_dtype, device):
    t, inter = shape
    g = create_generator(device, seed=0)
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn rejects a CPU generator for a device tensor; draw on CPU then move.
        x = torch.randn(t, 2 * inter, device="cpu", generator=g).to(
            device=device, dtype=cur_dtype
        )
    else:
        x = torch.randn(t, 2 * inter, device=device, generator=g).to(cur_dtype)
    # aclnnInplaceZero has no fp8e4m3fn kernel on Ascend; allocate int8 and
    # view as fp8 (bytes are identical to a zeroed fp8 buffer).
    yield dict(
        input=x,
        output=torch.zeros(t, inter, dtype=torch.int8, device=device).view(
            torch.float8_e4m3fn
        ),
        scale=torch.tensor([4.0], dtype=torch.float32, device=device),
        num_tokens_tensor=torch.tensor([t], dtype=torch.int32, device=device),
        expected_num_tokens=t,
        intermediate_size=inter,
    )


@pytest.mark.silu_mul_static_tensorwise_quant
def test_perf_silu_mul_static_tensorwise_quant():
    gems_op = flaggems_sglang.get_op("silu_mul_static_tensorwise_quant")
    if gems_op is None:
        pytest.skip("moe/silu_mul_static_tensorwise_quant not implemented yet")
    bench = OpBenchmark(
        op_name="silu_mul_static_tensorwise_quant",
        torch_op=get_reference("silu_mul_static_tensorwise_quant"),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="num_tokens, intermediate",
    )
    bench.set_gems(gems_op)
    bench.run()

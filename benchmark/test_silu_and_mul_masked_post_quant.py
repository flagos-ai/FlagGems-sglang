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

"""Benchmark for moe/silu_and_mul_masked_post_quant."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

_TOKENS_PADDED = 256
_GROUP = 128
# (expert_num, hidden) — all rows live (masked_m == 256).
# hidden must be >= _GROUP: a smaller hidden yields zero quantization
# groups, the kernel never launches and the row cannot be timed.
SHAPES = [(e, 4096) for e in (4, 8, 32)]
MORE_SHAPES = [(4, 128), (8, 256), (16, 1024)]


def _input_fn(shape, cur_dtype, device):
    expert_num, hidden = shape
    g = create_generator(device, seed=0)
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn rejects a CPU generator for a device tensor; draw on CPU then move.
        inp = (
            torch.randn(
                expert_num,
                _TOKENS_PADDED,
                hidden * 2,
                generator=g,
                device="cpu",
                dtype=torch.float32,
            )
            .to(cur_dtype)
            .to(device)
        )
    else:
        inp = torch.randn(
            expert_num,
            _TOKENS_PADDED,
            hidden * 2,
            generator=g,
            device=device,
            dtype=torch.float32,
        ).to(cur_dtype)
    masked_m = torch.full(
        (expert_num,), _TOKENS_PADDED, dtype=torch.int32, device=device
    )
    yield dict(input=inp, quant_group_size=_GROUP, masked_m=masked_m)


@pytest.mark.silu_and_mul_masked_post_quant
def test_perf_silu_and_mul_masked_post_quant():
    gems_op = flaggems_sglang.get_op("silu_and_mul_masked_post_quant")
    if gems_op is None:
        pytest.skip("moe/silu_and_mul_masked_post_quant not implemented yet")
    bench = OpBenchmark(
        op_name="silu_and_mul_masked_post_quant",
        torch_op=get_reference("silu_and_mul_masked_post_quant"),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="expert_num, hidden",
    )
    bench.set_gems(gems_op)
    bench.run()

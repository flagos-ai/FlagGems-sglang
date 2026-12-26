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

"""Benchmark for moe/fused_append_shared_experts."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

SHAPES = [(m, 8, 1) for m in (1, 8, 64, 512, 4096)]
MORE_SHAPES = [(16384, 8, 1)]

_N_BASE = 256
_SEED = 9
_SCALE = 0.25


def _input_fn(shape, cur_dtype, device):
    m, k, s = shape
    g = create_generator(device, seed=_SEED)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device sampling rejects a CPU generator; draw on CPU then move.
        topk_ids = torch.randint(
            0, _N_BASE, (m, k), device="cpu", generator=g, dtype=torch.int32
        ).to(device)
        topk_weights = torch.rand(
            m, k, dtype=cur_dtype, device="cpu", generator=g
        ).to(device)
    else:
        topk_ids = torch.randint(
            0, _N_BASE, (m, k), device=device, generator=g, dtype=torch.int32
        )
        topk_weights = torch.rand(
            m, k, dtype=cur_dtype, device=device, generator=g
        )
    yield topk_ids, topk_weights, s, _SCALE, _N_BASE


def _case_fn(shape, cur_dtype):
    m, k, s = shape
    yield BenchmarkCasePlan(
        shape={"topk_ids": (m, k), "topk_weights": (m, k)},
        params={
            "configuration": shape,
            "seed": _SEED,
            "num_fused_shared_experts": s,
            "scale_factor": _SCALE,
            "N": _N_BASE,
        },
        builder_args=(shape,),
    )


@pytest.mark.fused_append_shared_experts
def test_perf_fused_append_shared_experts():
    shapes = list(SHAPES)
    if (
        flaggems_sglang.vendor_name == "metax"
        and "C588" in torch.cuda.get_device_name()
    ):
        shapes.extend((m, 4, 1) for m in (7, 513, 4096, 4097))
    bench = OpBenchmark(
        op_name="fused_append_shared_experts",
        torch_op=get_reference("fused_append_shared_experts"),
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.float32],
        shapes=shapes,
        more_shapes=MORE_SHAPES,
        shape_desc="num_tokens, topk, num_shared_experts",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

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

"""Benchmark for activation_norm/rmsnorm_hf."""

import pytest

import flaggems_sglang
from baseline import rmsnorm_hf as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark


def _build_inputs(plan, cur_dtype, device):
    bs, hidden = plan.builder_args[0]
    if flaggems_sglang.vendor_name == "enflame":
        import torch

        # torch_gcu rejects a device generator; draw on CPU then move.
        g = torch.Generator(device="cpu").manual_seed(9)
        x = (
            torch.randn(
                bs, hidden, dtype=torch.float32, device="cpu", generator=g
            )
            .to(cur_dtype)
            .to(device)
        )
        w = (
            torch.randn(hidden, dtype=torch.float32, device="cpu", generator=g)
            .to(cur_dtype)
            .to(device)
        )
        return (x, w, 1e-6)
    return workload.build_inputs(
        {"bs": bs, "hidden": hidden}, cur_dtype, device
    )[0]


def _case_fn(shape, cur_dtype):
    num_tokens, hidden = shape
    yield BenchmarkCasePlan(
        shape={"x": (num_tokens, hidden), "w": (hidden,)},
        params={
            "configuration": shape,
            "seed": 9,
            "num_tokens": num_tokens,
            "hidden": hidden,
        },
        builder_args=(shape,),
    )


@pytest.mark.rmsnorm_hf
def test_perf_rmsnorm_hf():
    bench = OpBenchmark(
        op_name="rmsnorm_hf",
        torch_op=get_reference("rmsnorm_hf"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="num_tokens, hidden",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

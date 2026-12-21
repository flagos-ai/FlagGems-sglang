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

"""Benchmark for norm/fused_eh_norm."""

import pytest

import flaggems_sglang
from baseline import fused_eh_norm as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark


def _build_inputs(plan, cur_dtype, device):
    (shape,) = plan.builder_args
    if flaggems_sglang.vendor_name == "enflame":
        import torch

        # torch_gcu rejects a device generator; draw on CPU then move.
        num_tokens, hidden = shape
        g = torch.Generator(device="cpu").manual_seed(0)
        inputs_embeds = (
            torch.randn(
                num_tokens,
                hidden,
                dtype=torch.float32,
                device="cpu",
                generator=g,
            )
            .to(cur_dtype)
            .to(device)
        )
        previous_hidden = (
            torch.randn(
                num_tokens,
                hidden,
                dtype=torch.float32,
                device="cpu",
                generator=g,
            )
            .to(cur_dtype)
            .to(device)
        )
        enorm_weight = (
            torch.randn(hidden, dtype=torch.float32, device="cpu", generator=g)
            .to(cur_dtype)
            .to(device)
        )
        hnorm_weight = (
            torch.randn(hidden, dtype=torch.float32, device="cpu", generator=g)
            .to(cur_dtype)
            .to(device)
        )
        return (
            inputs_embeds,
            previous_hidden,
            enorm_weight,
            hnorm_weight,
            {"eps": 1e-6},
        )
    return workload.build_case(shape, cur_dtype, device)


def _case_fn(shape, cur_dtype):
    num_tokens, hidden = shape
    yield BenchmarkCasePlan(
        shape={
            "inputs_embeds": (num_tokens, hidden),
            "previous_hidden": (num_tokens, hidden),
            "enorm_weight": (hidden,),
            "hnorm_weight": (hidden,),
        },
        params={
            "configuration": shape,
            "seed": 0,
            "num_tokens": num_tokens,
            "hidden": hidden,
        },
        builder_args=(shape,),
    )


@pytest.mark.fused_eh_norm
def test_perf_fused_eh_norm():
    bench = OpBenchmark(
        op_name="fused_eh_norm",
        torch_op=get_reference("fused_eh_norm"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="num_tokens, hidden",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

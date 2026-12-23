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

"""Benchmark for mamba/layernorm_gated."""

import pytest

import flaggems_sglang
from baseline import mamba_layernorm_gated as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark

# Shapes match kernel-comp-baseline/problems/mamba/layernorm_gated.
# ``group_size == n`` is equivalent to the single-group default.


def _build_inputs(plan, cur_dtype, device):
    (shape,) = plan.builder_args
    if flaggems_sglang.vendor_name == "enflame":
        import torch

        # enflame rejects device generators; draw on CPU then move.
        m, n, group_size = shape
        g = torch.Generator(device="cpu").manual_seed(0)
        x = (
            torch.randn(m, n, generator=g, device="cpu", dtype=torch.float32)
            .to(cur_dtype)
            .to(device)
        )
        weight = (
            torch.randn(n, generator=g, device="cpu", dtype=torch.float32)
            .to(cur_dtype)
            .to(device)
        )
        bias = (
            torch.randn(n, generator=g, device="cpu", dtype=torch.float32)
            .to(cur_dtype)
            .to(device)
        )
        z = (
            torch.randn(m, n, generator=g, device="cpu", dtype=torch.float32)
            .to(cur_dtype)
            .to(device)
        )
        return (
            x,
            weight,
            bias,
            workload.EPS,
            dict(z=z, group_size=group_size),
        )
    return workload.build_case(shape, cur_dtype, device)


def _case_fn(shape, cur_dtype):
    m, n, group_size = shape
    yield BenchmarkCasePlan(
        shape={"x": (m, n), "weight": (n,), "bias": (n,), "z": (m, n)},
        params={
            "configuration": shape,
            "seed": 0,
            "EPS": workload.EPS,
            "m": m,
            "n": n,
            "group_size": group_size,
        },
        baseline_key=workload.key_shape(
            {"m": m, "n": n, "group_size": group_size}
        ),
        builder_args=(shape,),
    )


@pytest.mark.mamba_layernorm_gated
def test_perf_mamba_layernorm_gated():
    bench = OpBenchmark(
        op_name="mamba_layernorm_gated",
        torch_op=get_reference("mamba_layernorm_gated"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="m, n, group_size",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

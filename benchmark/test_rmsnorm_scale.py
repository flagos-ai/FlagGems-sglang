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

"""Benchmark for diffusion/rmsnorm_scale."""

import pytest
import torch

import flaggems_sglang
from baseline import rmsnorm_scale as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark


def _build_inputs(plan, cur_dtype, device):
    rows, dim = plan.builder_args[0]
    if flaggems_sglang.vendor_name == "enflame":
        # enflame rejects device generators; draw on CPU and move.
        args = workload.build_inputs(
            {"rows": rows, "dim": dim}, cur_dtype, "cpu"
        )[0]
        return tuple(
            a.to(device) if isinstance(a, torch.Tensor) else a for a in args
        )
    return workload.build_inputs(
        {"rows": rows, "dim": dim}, cur_dtype, device
    )[0]


def _case_fn(shape, cur_dtype):
    num_rows, hidden = shape
    yield BenchmarkCasePlan(
        shape={
            "x": (num_rows, hidden),
            "weight": (hidden,),
            "scale": (num_rows, hidden),
        },
        params={
            "configuration": shape,
            "seed": 9,
            "num_rows": num_rows,
            "hidden": hidden,
        },
        builder_args=(shape,),
    )


@pytest.mark.rmsnorm_scale
def test_perf_rmsnorm_scale():
    bench = OpBenchmark(
        op_name="rmsnorm_scale",
        torch_op=get_reference("rmsnorm_scale"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="num_rows, hidden",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

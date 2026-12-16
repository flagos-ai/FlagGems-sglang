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

"""Benchmark for diffusion/residual_gate_add."""

import pytest
import torch

import flaggems_sglang
from baseline import residual_gate_add as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark


def _build_inputs(plan, cur_dtype, device):
    (shape,) = plan.builder_args
    if flaggems_sglang.vendor_name == "enflame":
        # GCU rejects an explicit device generator; draw the same CPU stream.
        rows, hidden, broadcast = shape
        broadcast = bool(broadcast)
        g = torch.Generator(device="cpu").manual_seed(0)

        def r(*s):
            return (
                torch.randn(*s, dtype=torch.float32, device="cpu", generator=g)
                .to(cur_dtype)
                .to(device)
            )

        gate = r(1, hidden) if broadcast else r(rows, hidden)
        residual = r(rows, hidden)
        update = r(rows, hidden)
        return residual, update, gate
    return workload.build_case(shape, cur_dtype, device)


def _case_fn(shape, cur_dtype):
    rows, hidden, broadcast = shape
    yield BenchmarkCasePlan(
        shape={
            "residual": (rows, hidden),
            "update": (rows, hidden),
            "gate": (1, hidden) if broadcast else (rows, hidden),
        },
        params={
            "configuration": shape,
            "seed": 0,
            "rows": rows,
            "hidden": hidden,
            "broadcast": broadcast,
        },
        builder_args=(shape,),
        baseline_key=workload.key_shape(workload.binding_for_case(shape)),
    )


@pytest.mark.residual_gate_add
def test_perf_residual_gate_add():
    bench = OpBenchmark(
        op_name="residual_gate_add",
        torch_op=get_reference("residual_gate_add"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="rows, hidden, broadcast",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

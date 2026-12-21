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

"""Benchmark for diffusion/layernorm_scale_shift_gate_select01."""

import pytest
import torch

import flaggems_sglang
from baseline import layernorm_scale_shift_gate_select01 as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark


def _build_inputs(plan, cur_dtype, device):
    (shape,) = plan.builder_args
    if flaggems_sglang.vendor_name == "enflame":
        # enflame rejects device generators; draw on CPU then move.
        batch, length, hidden = shape
        g = torch.Generator(device="cpu").manual_seed(9)

        def _t(*s):
            return (
                torch.randn(*s, dtype=torch.float32, device="cpu", generator=g)
                .to(cur_dtype)
                .to(device)
            )

        index = torch.randint(
            0, 2, (batch, length), device="cpu", generator=g, dtype=torch.int32
        ).to(device)
        return (
            _t(batch, length, hidden),
            None,
            None,
            _t(batch, hidden),
            _t(batch, hidden),
            _t(batch, hidden),
            _t(batch, hidden),
            _t(batch, hidden),
            _t(batch, hidden),
            index,
            workload._EPS,
        )
    return workload.build_case(shape, cur_dtype, device)


def _case_fn(shape, cur_dtype):
    batch, seq, hidden = shape
    yield BenchmarkCasePlan(
        shape={
            "x": (batch, seq, hidden),
        },
        params={
            "configuration": shape,
            "seed": 9,
            "batch": batch,
            "seq": seq,
            "hidden": hidden,
        },
        builder_args=(shape,),
    )


@pytest.mark.layernorm_scale_shift_gate_select01
def test_perf_layernorm_scale_shift_gate_select01():
    bench = OpBenchmark(
        op_name="layernorm_scale_shift_gate_select01",
        torch_op=get_reference("layernorm_scale_shift_gate_select01"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="batch, seq, hidden",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

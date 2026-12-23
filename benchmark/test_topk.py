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

"""Benchmark for moe/topk."""

import pytest

import flaggems_sglang
from baseline import topk as workload
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark


def _build_inputs(plan, cur_dtype, device):
    (shape,) = plan.builder_args
    if flaggems_sglang.vendor_name == "enflame":
        result = workload.build_case(shape, cur_dtype, "cpu")
        return tuple(
            t.to(device) if isinstance(t, __import__("torch").Tensor) else t
            for t in result
        )
    return workload.build_case(shape, cur_dtype, device)


def _case_fn(shape, cur_dtype):
    num_tokens, num_experts, k, bias_pattern = shape
    yield BenchmarkCasePlan(
        shape={
            "hidden_states": (num_tokens, 2048),
            "gating_output": (num_tokens, num_experts),
        },
        params={
            "configuration": shape,
            "seed": 9,
            "num_tokens": num_tokens,
            "num_experts": num_experts,
            "k": k,
            "bias_pattern": bias_pattern,
        },
        builder_args=(shape,),
        baseline_key=workload.key_shape(
            {"num_tokens": num_tokens, "num_experts": num_experts, "k": k}
        ),
    )


@pytest.mark.topk
def test_perf_topk():
    bench = OpBenchmark(
        op_name="topk",
        torch_op=get_reference("topk"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="num_tokens, num_experts, k, bias_pattern",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

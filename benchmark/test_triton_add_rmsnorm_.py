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

"""Per-shape latency of in-place add + RMSNorm."""

from functools import partial

import pytest
import torch

import flaggems_sglang
from baseline.triton_add_rmsnorm_ import BENCHMARK_CASES, EPS
from flaggems_sglang.ops.triton_add_rmsnorm_ import (
    triton_add_rmsnorm_ as triton_baseline,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

# Large representative bfloat16 shapes only; boundary/small shapes run in tests/.
SHAPES = BENCHMARK_CASES


def _input_fn(shape, current_dtype, device):
    _, row_count, hidden_size, _, weight_dtype = shape
    # Repeated in-place calls stay at the same inputs.
    yield (
        torch.zeros(
            (row_count, hidden_size), device=device, dtype=current_dtype
        ),
        torch.zeros(
            (row_count, hidden_size), device=device, dtype=current_dtype
        ),
        torch.ones(
            (hidden_size,), device=device, dtype=getattr(torch, weight_dtype)
        ),
        EPS,
    )


def _case_fn(shape, current_dtype, version):
    case_code, row_count, hidden_size, dtype, weight_dtype = shape
    if getattr(torch, dtype) != current_dtype:
        return
    yield BenchmarkCasePlan(
        shape={
            "x": (row_count, hidden_size),
            "residual": (row_count, hidden_size),
            "weight": (hidden_size,),
        },
        params=dict(
            case_code=case_code,
            version=version,
            input_dtype=dtype,
            weight_dtype=weight_dtype,
            eps=EPS,
        ),
        builder_args=(shape,),
    )


@pytest.mark.triton_add_rmsnorm_
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_perf_triton_add_rmsnorm(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    bench = OpBenchmark(
        op_name="triton_add_rmsnorm_",
        torch_op=triton_baseline,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        shape_desc="case code, row count, hidden size, input dtype, weight dtype",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

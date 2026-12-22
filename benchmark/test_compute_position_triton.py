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

"""Benchmark for attention/compute_position_triton."""

from functools import partial

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.compute_position_triton import (
    compute_position_triton as triton_baseline,
)

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark

# Pruned large/representative cases selected from the final v2 results on Ascend and Hygon.
# Redundant/small P01, P02, P04, P05, P07-P12, P14, P15 remain in tests/test_compute_position_triton.py.
POSITION_CASES = [
    ("P03", tuple((73 * i) % 512 + 1 for i in range(1024)), 17, "int32"),
    ("P06", tuple((73 * i) % 512 + 1 for i in range(256)), 17, "int32"),
    (
        "P13",
        tuple(i % 3 for i in range(512)),
        2147483665,
        "int64",
    ),
    ("P16", (65536,) * 1, 55296, "int32"),
    ("P17", (131072,) * 1, 55296, "int32"),
    ("P18", (256,) * 256, 55296, "int32"),
    ("P19", (64,) * 1024, 55296, "int32"),
    (
        "P20",
        tuple((73 * i) % 512 + 1 for i in range(1024)),
        4294967294,
        "int64",
    ),
]


def _position_case_fn(shape, cur_dtype, version):
    code, lengths, prefix, dtype = shape
    num_requests = len(lengths)
    yield BenchmarkCasePlan(
        shape={
            "prefix": (0 if prefix is None else num_requests,),
            "lengths": (num_requests,),
        },
        params={
            "case_code": code,
            "version": version,
            "lengths": lengths,
            "prefix": prefix,
            "input_dtype": dtype,
            "total": sum(lengths),
        },
        builder_args=(shape,),
    )


def _build_position_inputs(plan, cur_dtype, device):
    _, lengths, prefix, _ = plan.builder_args[0]
    prefixes = [] if prefix is None else [prefix] * len(lengths)
    return (
        torch.tensor(prefixes, dtype=cur_dtype, device=device),
        torch.tensor(lengths, dtype=cur_dtype, device=device),
        sum(lengths),
    )


def _run_position_benchmark(cases, dtype, version):
    bench = OpBenchmark(
        op_name="compute_position_triton",
        torch_op=triton_baseline,
        case_fn=partial(_position_case_fn, version=version),
        build_inputs_fn=_build_position_inputs,
        dtypes=[dtype],
        shapes=cases,
        shape_desc="case, lengths, prefix, dtype",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()


@pytest.mark.compute_position_triton
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
def test_perf_compute_position_triton_versions(version, dtype, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    cases = [
        case for case in POSITION_CASES if getattr(torch, case[3]) == dtype
    ]
    _run_position_benchmark(cases, dtype, version)

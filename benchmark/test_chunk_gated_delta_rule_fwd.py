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

"""Benchmark for linear-attn/chunk_gated_delta_rule_fwd."""

import pytest
import torch

import flaggems_sglang
from baseline import chunk_gated_delta_rule_fwd as workload
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark

# (B, T, H, K, V).


def _build_inputs(plan, cur_dtype, device):
    (shape,) = plan.builder_args
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn/rand reject a CPU generator on device tensors; draw on CPU.
        B, T, H, K, V = shape
        g = create_generator("cpu", seed=9)
        q = (
            torch.randn(B, T, H, K, dtype=torch.float32, generator=g)
            .to(cur_dtype)
            .to(device)
        )
        k = (
            torch.randn(B, T, H, K, dtype=torch.float32, generator=g)
            .to(cur_dtype)
            .to(device)
        )
        v = (
            torch.randn(B, T, H, V, dtype=torch.float32, generator=g)
            .to(cur_dtype)
            .to(device)
        )
        u = torch.rand(B, T, H, dtype=torch.float32, generator=g).to(device)
        gate = torch.nn.functional.logsigmoid(u)
        beta = torch.rand(B, T, H, dtype=torch.float32, generator=g).to(device)
        scale = K**-0.5
        return (
            q,
            k,
            v,
            gate,
            beta,
            scale,
            None,
            False,
            None,
            {"use_qk_l2norm_in_kernel": True},
        )
    return workload.build_case(shape, cur_dtype, device)


def _case_fn(shape, cur_dtype):
    B, T, H, K, V = shape
    yield BenchmarkCasePlan(
        shape={
            "q": (B, T, H, K),
            "k": (B, T, H, K),
            "v": (B, T, H, V),
        },
        params={
            "configuration": shape,
            "seed": 9,
            "B": B,
            "T": T,
            "H": H,
            "K": K,
            "V": V,
        },
        builder_args=(shape,),
        baseline_key=workload.key_shape(workload.binding_for_case(shape)),
    )


@pytest.mark.chunk_gated_delta_rule_fwd
def test_perf_chunk_gated_delta_rule_fwd():
    bench = OpBenchmark(
        op_name="chunk_gated_delta_rule_fwd",
        torch_op=get_reference("chunk_gated_delta_rule_fwd"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=workload.DTYPES,
        shapes=workload.SHAPES,
        more_shapes=workload.MORE_SHAPES,
        shape_desc="B, T, H, K, V",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

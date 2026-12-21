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

"""Benchmark gated normalization against the generic Triton implementation."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.layer_norm_gated_fwd import (
    layer_norm_gated_fwd as generic_layer_norm_gated_fwd,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# T, D, activation, is_rms_norm, has_weight, has_bias, residual_mode.
# Preserve the original full-grid order because case IDs include the ordinal.
SHAPES = list(
    dict.fromkeys(
        [
            (t, d, "sigmoid", True, True, False, "none")
            for t, d in (
                (1, 128),
                (32, 128),
                (3072, 128),
                (4096, 128),
                (1, 512),
                (128, 512),
                (1, 513),
                (128, 513),
                (1, 2048),
                (512, 2048),
                (4096, 2048),
                (1, 4096),
                (512, 4096),
            )
        ]
        + [
            (37, 128, "swish", False, True, True, "none"),
            (83, 512, "silu", False, True, True, "input"),
            (37, 513, "swish", False, True, True, "fp32"),
            (512, 2048, "swish", True, True, False, "input"),
            (83, 256, "sigmoid", True, False, True, "fp32"),
            (37, 1024, "silu", False, False, False, "none"),
            (3072, 128, "sigmoid", True, True, False, "save_fp32"),
        ]
        + [
            (t, d, "sigmoid", True, True, False, "none")
            for t in (128, 129, 256, 512, 1024, 3071, 3072, 3073, 4096)
            for d in (64, 128, 256, 512)
        ]
        + [
            (t, 128, activation, True, True, False, "none")
            for t in (8192, 16384, 32768)
            for activation in ("sigmoid", "silu")
        ]
    )
)


def make_inputs(shape, cur_dtype, device):
    t, d, activation, is_rms_norm, has_weight, has_bias, residual_mode = shape
    generator = torch.Generator(device=device).manual_seed(2026)

    def randn(size, dtype=cur_dtype):
        return torch.randn(
            size, generator=generator, device=device, dtype=torch.float32
        ).to(dtype)

    residual = None
    if residual_mode in ("input", "fp32"):
        residual = randn(
            (t, d),
            torch.float32 if residual_mode == "fp32" else cur_dtype,
        )
    kwargs = dict(
        x=randn((t, d)),
        g=randn((t, d)),
        weight=randn((d,)) if has_weight else None,
        bias=randn((d,)) if has_bias else None,
        activation=activation,
        eps=1e-5,
        residual=residual,
        # The upstream default out_dtype=None overwrites x. An explicit
        # dtype keeps inputs identical across reference/candidate calls and
        # repeated timing iterations without charging a clone to either op.
        out_dtype=cur_dtype,
        residual_dtype=(
            torch.float32 if residual_mode == "save_fp32" else None
        ),
        is_rms_norm=is_rms_norm,
    )
    return kwargs


def _input_fn(shape, cur_dtype, device):
    yield (make_inputs(shape, cur_dtype, device),)


def _case_fn(shape, cur_dtype):
    t, d, activation, rms, weight, bias, residual_mode = shape
    yield BenchmarkCasePlan(
        shape={
            "x": (t, d),
            "g": (t, d),
            "weight": (d,) if weight else None,
            "bias": (d,) if bias else None,
            "residual": (t, d) if residual_mode in ("input", "fp32") else None,
        },
        params={
            "configuration": shape,
            "seed": 2026,
            "activation": activation,
            "is_rms_norm": rms,
            "has_weight": weight,
            "has_bias": bias,
            "residual_mode": residual_mode,
            "eps": 1e-5,
            "out_dtype": str(cur_dtype),
        },
        builder_args=(shape,),
    )


@pytest.mark.layer_norm_gated_fwd
def test_perf_layer_norm_gated_fwd():
    bench = OpBenchmark(
        op_name="layer_norm_gated_fwd",
        torch_op=generic_layer_norm_gated_fwd,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=list(DTYPES),
        shapes=SHAPES,
        shape_desc=(
            "T, D, activation, is_rms_norm, has_weight, has_bias, "
            "residual_mode"
        ),
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark exact group selection for equal-width FP32 score rows."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.runtime import torch_device_fn

from .attri_util import DSA_KPOOL_TOPK_SHAPES
from .cases import BenchmarkCasePlan
from .conftest import Config
from .op_benchmark import OpBenchmark


def _torch_topk(scores, _lengths):
    indices = torch.argsort(scores, dim=-1, descending=True, stable=True)
    return indices[:, :512].to(torch.int32).contiguous()


def _case_fn(shape, _dtype):
    rows, groups = shape
    yield BenchmarkCasePlan(
        shape={"scores": (rows, groups), "lengths": (rows,)},
        params={"context_tokens": groups * 4, "topk_groups": 512, "seed": 13},
        builder_args=(rows, groups),
    )


def _build_inputs(plan, dtype, device):
    rows, groups = plan.builder_args
    generator = torch.Generator(device=device).manual_seed(plan.params["seed"])
    scores = torch.randn(
        rows, groups, dtype=dtype, device=device, generator=generator
    )
    lengths = torch.full((rows,), groups, dtype=torch.int32, device=device)
    return scores, lengths


@pytest.mark.dsa_kpool_topk
def test_perf_dsa_kpool_topk():
    if (
        not (Config.query or Config.list_cases)
        and not torch_device_fn.is_available()
    ):
        pytest.skip("requires an available accelerator")
    bench = OpBenchmark(
        op_name="dsa_kpool_topk",
        torch_op=_torch_topk,
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=[torch.float32],
        shapes=DSA_KPOOL_TOPK_SHAPES,
        more_shapes=[(1, 512), (1, 76800)],
        shape_desc="rows, groups",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

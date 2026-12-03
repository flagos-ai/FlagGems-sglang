# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark exact group selection for paged and ragged FP32 score rows."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.runtime import torch_device_fn

from .attri_util import DSA_KPOOL_TOPK_SHAPES
from .cases import BenchmarkCasePlan
from .conftest import Config
from .op_benchmark import OpBenchmark


def _torch_topk(scores, lengths, *, row_starts=None, max_group_length=None):
    if row_starts is not None:
        columns = torch.arange(max_group_length, device=scores.device)
        scores = scores.gather(1, row_starts[:, None] + columns)
        scores = scores.masked_fill(columns >= lengths[:, None], -torch.inf)
    indices = torch.argsort(scores, dim=-1, descending=True, stable=True)
    indices = indices[:, :512].to(torch.int32).contiguous()
    if row_starts is not None:
        indices.masked_fill_(indices >= lengths[:, None], -1)
    return indices


def _case_fn(shape, _dtype):
    rows, groups, *layout = shape
    ragged = bool(layout)
    backing_width = groups * 3 if ragged else groups
    params = {"context_tokens": groups * 4, "topk_groups": 512, "seed": 13}
    if ragged:
        params["layout"] = "ragged"
    yield BenchmarkCasePlan(
        shape={"scores": (rows, backing_width), "lengths": (rows,)},
        params=params,
        builder_args=(rows, groups, backing_width),
    )


def _build_inputs(plan, dtype, device):
    rows, groups, backing_width = plan.builder_args
    generator = torch.Generator(device=device).manual_seed(plan.params["seed"])
    scores = torch.randn(
        rows, backing_width, dtype=dtype, device=device, generator=generator
    )
    if plan.params.get("layout") == "ragged":
        lengths = torch.tensor(
            [31, 512, 20_480, 32_768, 51_200, 65_535, 76_800, groups],
            dtype=torch.int32,
            device=device,
        )
        starts = (
            torch.arange(rows, dtype=torch.int32, device=device)
            * (groups // 5)
            + 1
        )
        return (
            scores,
            lengths,
            {"row_starts": starts, "max_group_length": groups},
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
        more_shapes=[
            (1, 512),
            (1, 76_800),
            (4, 65_535),
            (4, 262_143),
            (8, 262_144, "ragged"),
        ],
        shape_desc="rows, groups",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

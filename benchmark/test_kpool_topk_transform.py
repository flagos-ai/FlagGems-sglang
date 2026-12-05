# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.runtime import torch_device_fn

from .cases import BenchmarkCasePlan
from .conftest import Config
from .op_benchmark import OpBenchmark


def _case_fn(shape, _dtype):
    rows, width, cutoff, layout = shape
    backing = width * 3 if layout == "ragged" else width
    yield BenchmarkCasePlan(
        shape={"scores": (rows, backing), "lengths": (rows,)},
        params={
            "layout": layout,
            "group_topk": cutoff,
            "context_tokens": width * 4,
        },
        builder_args=(rows, width, cutoff, layout, backing),
    )


def _build_inputs(plan, dtype, device):
    rows, width, cutoff, layout, backing = plan.builder_args
    generator = torch.Generator(device=device).manual_seed(13)
    score = torch.randn(
        (rows, backing), dtype=dtype, device=device, generator=generator
    )
    args = {"max_group_length": width}
    if layout == "ragged":
        lengths = torch.tensor(
            [31, 512, 20_480, 32_768, 51_200, 65_535, 76_800, width],
            dtype=torch.int32,
            device=device,
        )
        args["row_starts"] = (
            torch.arange(rows, dtype=torch.int32, device=device) * (width // 5)
            + 1
        )
        args["topk_indices_offset"] = (
            torch.arange(rows, dtype=torch.int32, device=device) * 1024
        )
    else:
        lengths = torch.full(
            (rows,), width - 1, dtype=torch.int32, device=device
        )
        args["page_table"] = torch.arange(
            rows * width * 4, dtype=torch.int32, device=device
        ).view(rows, -1)
    args["seq_lens"] = lengths * 4 + 3
    return score, lengths, 4, cutoff * 4, args


@pytest.mark.dsa_kpool_topk
def test_perf_kpool_topk_transform():
    if (
        not (Config.query or Config.list_cases)
        and not torch_device_fn.is_available()
    ):
        pytest.skip("requires an available accelerator")
    bench = OpBenchmark(
        op_name="kpool_topk_transform",
        torch_op=get_reference("kpool_topk_transform"),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=[torch.float32],
        shapes=[
            (4, 300, 256, "paged"),
            (4, 20_480, 512, "paged"),
            (8, 262_144, 256, "ragged"),
            (8, 262_144, 512, "ragged"),
        ],
        shape_desc="rows, groups, group_topk, layout",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

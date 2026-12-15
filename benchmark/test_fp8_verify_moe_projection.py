# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference
from tests.test_fp8_verify_moe_projection import routing, values

from .op_benchmark import OpBenchmark

NAME = "fp8_verify_moe_projection"


def _inputs(shape, _dtype, device):
    rows, width, depth, experts = shape
    a, w, sa, sw, probs = values(rows, width, depth, experts, True)
    ids, groups, raw = routing(rows, experts)
    out = torch.empty((rows * 8, width), dtype=torch.bfloat16, device=device)
    yield tuple(t.to(device) for t in (a, w, sa, sw, probs, ids)), (
        tuple(t.to(device) for t in groups),
        tuple(t.to(device) for t in raw),
        out,
    )


def _reference(inputs, state):
    a, w, sa, sw, probs, _ = inputs
    groups, _, _ = state
    return get_reference(NAME)(a, w, sa, sw, groups, probs, down=True)


def _projection(inputs, state):
    a, w, sa, sw, probs, ids = inputs
    _, raw, out = state
    layout = gems.get_op("compact_fp8_verify_moe_routing")(*raw, 16)
    gems.get_op(NAME)(
        a, w, sa, sw, out, ids, probs, layout, 16, multiply_route_weight=True
    )
    return out


@pytest.mark.fp8_verify_moe_projection
@pytest.mark.skipif(gems.device != "musa", reason="MP31 TME projection")
def test_perf_fp8_verify_moe_projection():
    bench = OpBenchmark(
        op_name=NAME,
        torch_op=_reference,
        input_fn=_inputs,
        dtypes=[torch.float8_e4m3fn],
        shapes=[(6, 128, 256, 5), (96, 128, 256, 5), (385, 128, 256, 5)],
        shape_desc="rows, output width, input width, local experts",
    )
    bench.set_gems(_projection)
    bench.run()

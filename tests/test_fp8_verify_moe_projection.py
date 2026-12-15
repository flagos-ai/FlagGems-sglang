# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import triton

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

NAME = "fp8_verify_moe_projection"
FP8 = torch.float8_e4m3fn
pytestmark = [
    pytest.mark.fp8_verify_moe_projection,
    pytest.mark.skipif(gems.device != "musa", reason="MP31 TME projection"),
]


def routing(rows, expert_count, shift=0):
    ids = (torch.arange(rows * 8, dtype=torch.int32) + shift) % (
        expert_count * 3
    )
    ids[ids >= expert_count] = -1
    groups = tuple((ids == i).nonzero().flatten() for i in range(expert_count))
    slots = rows * 8
    capacity = triton.cdiv(slots, 16) + expert_count + 1
    experts = torch.full((capacity,), -1, dtype=torch.int32)
    packed = torch.full((capacity * 16,), slots, dtype=torch.int32)
    used = 1
    for expert, local in enumerate(groups):
        tiles = triton.cdiv(local.numel(), 16)
        packed[used * 16 : used * 16 + local.numel()] = local
        experts[used : used + tiles] = expert
        used += tiles
    post = torch.tensor([used * 16], dtype=torch.int32)
    return ids.view(rows, 8), groups, (packed, experts, post)


def values(rows, width, depth, experts, down):
    rng = torch.Generator().manual_seed(23)
    row_count = rows * 8 if down else rows
    a = torch.randint(
        -4, 5, (row_count, depth), dtype=torch.int8, generator=rng
    ).to(FP8)
    w = torch.randint(
        -4, 5, (experts, width, depth), dtype=torch.int8, generator=rng
    ).to(FP8)
    a_scale = torch.full((row_count, depth // 128), 0.125)
    b_scale = torch.full((experts, width // 128, depth // 128), 0.25)
    probabilities = torch.randint(1, 9, (rows, 8), generator=rng).float() / 16
    return a, w, a_scale, b_scale, probabilities


def _check(output, expected, ids, down):
    valid = (
        torch.ones(ids.numel(), dtype=torch.bool)
        if down
        else ids.flatten() >= 0
    )
    torch.testing.assert_close(
        output.cpu()[valid], expected[valid], atol=0, rtol=0
    )


@pytest.mark.parametrize("rows", [1, 33, 129])
@pytest.mark.parametrize("down", [False, True])
def test_projection(rows, down):
    experts, width, depth = 5, 128, 256
    a, w, sa, sw, probs = values(rows, width, depth, experts, down)
    ids, groups, layout = routing(rows, experts)
    device = "musa"
    output = torch.full(
        (rows * 8, width), -99, dtype=torch.bfloat16, device=device
    )
    compact = gems.get_op("compact_fp8_verify_moe_routing")
    op = gems.get_op(NAME)
    projected = compact(*(t.to(device) for t in layout), 16)
    op(
        a.to(device),
        w.to(device),
        sa.to(device),
        sw.to(device),
        output,
        ids.to(device),
        probs.to(device),
        projected,
        16,
        multiply_route_weight=down,
    )
    reference = get_reference(NAME)(a, w, sa, sw, groups, probs, down=down)
    _check(output, reference, ids, down)


def test_changed_routes_and_input_graph():
    rows, experts, width, depth = 29, 5, 128, 256
    a, w, sa, sw, probs = values(rows, width, depth, experts, True)
    ids, _, raw = routing(rows, experts)
    a_gpu, w_gpu, sa_gpu, sw_gpu, probs_gpu = (
        t.to("musa") for t in (a, w, sa, sw, probs)
    )
    fixed_ids = ids.to("musa")
    metadata = tuple(t.to("musa") for t in raw)
    out = torch.empty((rows * 8, width), device="musa", dtype=torch.bfloat16)
    compact = gems.get_op("compact_fp8_verify_moe_routing")
    op = gems.get_op(NAME)

    def run():
        layout = compact(*metadata, 16)
        op(
            a_gpu,
            w_gpu,
            sa_gpu,
            sw_gpu,
            out,
            fixed_ids,
            probs_gpu,
            layout,
            16,
            multiply_route_weight=True,
        )

    run()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        run()
    for shift, factor in ((8, -1.0), (0, 0.5)):
        change = (a.float() * factor).to(FP8)
        ids, groups, raw = routing(rows, experts, shift)
        for target, source in zip(metadata, raw):
            target.copy_(source)
        fixed_ids.copy_(ids)
        a_gpu.copy_(change)
        out.fill_(11)
        graph.replay()
        expected = get_reference(NAME)(
            change, w, sa, sw, groups, probs, down=True
        )
        _check(out, expected, ids, True)

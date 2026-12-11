# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

NAME = "per_token_group_quant_fp8_row_major"
pytestmark = [
    pytest.mark.per_token_group_quant_fp8_row_major,
    pytest.mark.skipif(gems.device != "musa", reason="MUSA row quantization"),
]


def _input(rows, width):
    rng = torch.Generator().manual_seed(358)
    x = torch.randn((rows, width), generator=rng).bfloat16()
    if rows:
        x[0, :128].zero_()
    return x


def _check(actual, source):
    expected = get_reference(NAME)(source)
    aq, scale = actual
    eq, expected_scale = expected
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)
    actual_bytes = aq.view(torch.uint8).cpu()
    expected_bytes = eq.view(torch.uint8)
    changed = actual_bytes != expected_bytes
    if not changed.any():
        return

    # Different reciprocal lowering can change rounding at FP8 midpoints.
    # An off-midpoint mismatch, skipped encoding, or sign flip still fails.
    torch.testing.assert_close(
        (
            actual_bytes[changed].to(torch.int16) - expected_bytes[changed]
        ).abs(),
        torch.ones_like(expected_bytes[changed], dtype=torch.int16),
        rtol=0,
        atol=0,
    )
    grouped = source.double().reshape(*expected_scale.shape, 128)
    bound = grouped.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    target = ((grouped * 448.0) / bound).reshape_as(source)[changed]
    observed = actual_bytes.view(torch.float8_e4m3fn).double()[changed]
    reference = eq.double()[changed]
    midpoint = (observed + reference) * 0.5
    torch.testing.assert_close(
        target, midpoint, rtol=2 * torch.finfo(torch.float32).eps, atol=0
    )


@pytest.mark.parametrize(
    "rows,width,groups",
    [(0, 128, 32), (1, 128, 32), (17, 3968, 32), (257, 4096, 64)],
)
def test_fp8_row_quant(rows, width, groups):
    x = _input(rows, width)
    _check(
        gems.get_op(NAME)(x.to("musa"), block_groups=groups),
        x,
    )


def test_fp8_row_quant_changed_inputs_graph():
    x = _input(37, 4096)
    device_input = x.to("musa")
    op = gems.get_op(NAME)
    quant, scale = op(device_input)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        op(device_input, output_q=quant, output_s=scale)
    for value in (x * 0.5, x.flip(0) * -2):
        device_input.copy_(value)
        quant.view(torch.uint8).fill_(0x7F)
        scale.fill_(-11)
        graph.replay()
        _check((quant, scale), value)


def test_fp8_row_quant_nonfinite_graph():
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    x[:, 4] = -2.0
    x[0, 0] = float("nan")
    x[1, 1] = float("inf")
    x[2, 2] = float("-inf")
    x[3].fill_(float("nan"))
    device_input = x.to("musa")
    op = gems.get_op(NAME)
    q, scale = op(device_input)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        op(device_input, output_q=q, output_s=scale)
    for source in (x, x.flip(0).flip(1).contiguous()):
        device_input.copy_(source)
        graph.replay()
        expected_q, expected_s = get_reference(NAME)(source)
        torch.testing.assert_close(scale.cpu(), expected_s, rtol=0, atol=0)
        torch.testing.assert_close(
            q.view(torch.uint8).cpu(),
            expected_q.view(torch.uint8),
            rtol=0,
            atol=0,
        )

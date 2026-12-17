# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

from . import conftest as cfg


def make_inputs(rows, device):
    logits = torch.arange(
        rows * 640, device=device, dtype=torch.float32
    ).reshape(rows, 640)
    starts = torch.arange(rows, device=device, dtype=torch.int32) % 4
    lengths = torch.tensor(
        [513, 0, 1, 511, 512, 600, 636], device=device, dtype=torch.int32
    )
    ends = starts + lengths[torch.arange(rows, device=device) % 7]
    return logits, starts, ends, 512


@pytest.mark.qwen4_qsa_topk
@pytest.mark.parametrize("rows", [1, 7, 64])
def test_reference_and_graph(rows):
    args = make_inputs(rows, cfg.device)
    reference = get_reference("qwen4_qsa_topk")
    expected = reference(
        *[x.cpu() if isinstance(x, torch.Tensor) else x for x in args]
    )
    torch.testing.assert_close(
        gems.qwen4_qsa_topk(*args).cpu(), expected, atol=0, rtol=0
    )
    device = torch.get_device_module(cfg.device)
    device.synchronize()
    graph = (
        torch.musa.MUSAGraph()
        if cfg.device == "musa"
        else torch.cuda.CUDAGraph()
    )
    with device.graph(graph):
        output = gems.qwen4_qsa_topk(*args)
    args[0].neg_()
    output.fill_(-99)
    graph.replay()
    device.synchronize()
    expected = reference(
        *[x.cpu() if isinstance(x, torch.Tensor) else x for x in args]
    )
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)


@pytest.mark.qwen4_qsa_topk
@pytest.mark.parametrize(
    "rows,cols",
    [
        (8, 1024),
        (16, 4096),
        (1024, 4096),
    ],
)
def test_unordered_radix_topk_matches_reference_multiset(rows, cols):
    gen = torch.Generator(device="cpu").manual_seed(123)
    logits = torch.randn((rows, cols), generator=gen, dtype=torch.float32).to(
        dtype=torch.bfloat16, device=cfg.device
    )
    starts = torch.zeros(rows, dtype=torch.int32, device=cfg.device)
    ends = torch.full((rows,), cols, dtype=torch.int32, device=cfg.device)
    ends[0] = 200  # length <= K early exit
    ends[1] = 512  # exact K early exit
    actual = gems.qwen4_qsa_topk(
        logits, starts, ends, 512, unordered=True
    ).cpu()
    reference = get_reference("qwen4_qsa_topk")
    expected = reference(logits.float().cpu(), starts.cpu(), ends.cpu(), 512)
    logits_cpu = logits.float().cpu()
    for r in range(rows):
        length = int(ends[r].item())
        if length <= 512:
            torch.testing.assert_close(
                actual[r, :length],
                torch.arange(length, dtype=torch.int32),
                atol=0,
                rtol=0,
            )
            assert (actual[r, length:] == -1).all()
        else:
            act_idx = actual[r].to(torch.int64)
            assert (act_idx >= 0).all() and (act_idx < length).all()
            assert torch.unique(act_idx).numel() == 512
            act_vals = torch.sort(
                logits_cpu[r, act_idx], descending=True
            ).values
            ref_vals = torch.sort(
                logits_cpu[r, expected[r].to(torch.int64)], descending=True
            ).values
            torch.testing.assert_close(act_vals, ref_vals, atol=0, rtol=0)

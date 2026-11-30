# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.ops.dsa_kpool_topk import dsa_kpool_topk as portable_topk

from . import conftest as cfg


def _reference(scores, lengths, starts=None):
    output = torch.full((len(lengths), 512), -1, dtype=torch.int32)
    for row, length in enumerate(lengths.tolist()):
        start = 0 if starts is None else starts[row].item()
        winners = scores[row, start : start + length].argsort(
            descending=True, stable=True
        )[:512]
        output[row, : winners.numel()] = winners.int()
    return output


@pytest.fixture(params=["registered", "portable"])
def selector(request):
    registered = gems.dsa_kpool_topk
    if request.param == "registered":
        return registered
    if registered is portable_topk:
        pytest.skip(
            "the registered entry point is already the portable selector"
        )
    return portable_topk


@pytest.mark.dsa_kpool_topk
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.skipif(
    cfg.device not in ("musa", "cuda"), reason="requires a GPU graph runtime"
)
def test_wide_kpool_topk_graph(ragged, selector):
    width = 262144
    # The physical table can exceed the 19-bit key field. Pack the
    # logical window width so in-window indices never overlap score bits.
    backing_width = 3 * width if ragged else 2 * width + 128
    scores = torch.arange(backing_width).remainder(997).float().repeat(4, 1)
    changed_scores = scores.flip(1)
    short = torch.tensor([0, 1024, 65535, 512], dtype=torch.int32)
    long = torch.tensor([20480, 65536, 76800, width], dtype=torch.int32)
    first = (
        torch.tensor([0, 600000, 262145, 420123], dtype=torch.int32)
        if ragged
        else None
    )
    second = (
        torch.tensor([600000, 419430, 222222, 510293], dtype=torch.int32)
        if ragged
        else None
    )
    scores_gpu = scores.to(cfg.device)
    lengths_gpu = short.to(cfg.device)
    starts_gpu = first.to(cfg.device) if ragged else None

    def select():
        return selector(
            scores_gpu,
            lengths_gpu,
            row_starts=starts_gpu,
            max_group_length=width,
        )

    if not ragged:
        assert selector(scores_gpu, lengths_gpu) is None
    device = torch.get_device_module(cfg.device)
    side = device.Stream()
    side.wait_stream(device.current_stream())
    graph = (
        torch.musa.MUSAGraph()
        if cfg.device == "musa"
        else torch.cuda.CUDAGraph()
    )
    with device.stream(side):
        torch.testing.assert_close(
            select().cpu(), _reference(scores, short, first)
        )
        with device.graph(graph, stream=side, capture_error_mode="relaxed"):
            output = select()
        for values, lengths, starts in (
            (scores, short, first),
            (changed_scores, long, second),
            (scores, short, first),
        ):
            scores_gpu.copy_(values)
            lengths_gpu.copy_(lengths)
            if ragged:
                starts_gpu.copy_(starts)
            output.fill_(-99)
            graph.replay()
            torch.testing.assert_close(
                output.cpu(), _reference(values, lengths, starts)
            )
    device.current_stream().wait_stream(side)


@pytest.mark.dsa_kpool_topk
@pytest.mark.skipif(
    cfg.device not in ("musa", "cuda"), reason="requires a Triton GPU"
)
def test_kpool_topk_score_order_and_padding(selector):
    scores = torch.tensor(
        [
            [
                -float("inf"),
                -1.0,
                -0.0,
                0.0,
                0.0,
                1.0,
                float("inf"),
                float("nan"),
            ]
        ],
        device=cfg.device,
        dtype=torch.float32,
    )
    lengths = torch.tensor([8], dtype=torch.int32, device=cfg.device)
    expected = torch.full((1, 512), -1, dtype=torch.int32)
    expected[0, :8] = torch.tensor([7, 6, 5, 3, 4, 2, 1, 0], dtype=torch.int32)
    torch.testing.assert_close(selector(scores, lengths).cpu(), expected)

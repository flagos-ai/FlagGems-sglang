# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from unittest.mock import Mock

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.ops.dsa_kpool_topk import dsa_kpool_topk as portable_topk

from . import conftest as cfg


def _require_gpu():
    if cfg.device in ("musa", "cuda"):
        device = torch.get_device_module(cfg.device)
        if device.is_available():
            return device
    pytest.skip("requires an available CUDA or MUSA accelerator")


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
def test_paged_topk_passes_logical_width(selector, monkeypatch):
    width = 262144
    scores = torch.empty(
        (1, 2 * width + 128), dtype=torch.float32, device="meta"
    )
    lengths = torch.empty((1,), dtype=torch.int32, device="meta")
    output = torch.empty((1, 512), dtype=torch.int32, device="meta")
    launch = Mock(return_value=output)
    monkeypatch.setattr(
        import_module(selector.__module__), "_dsa_kpool_topk", launch
    )

    assert selector(scores, lengths) is None
    launch.assert_not_called()
    assert selector(scores, lengths, max_group_length=width) is output
    launch.assert_called_once()
    assert launch.call_args.kwargs["max_group_length"] == width


@pytest.mark.dsa_kpool_topk
@pytest.mark.parametrize("ragged", [False, True])
def test_wide_kpool_topk_graph(ragged, selector):
    device = _require_gpu()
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
def test_kpool_topk_score_order_and_padding(selector):
    _require_gpu()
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
    torch.testing.assert_close(
        selector(scores, lengths).cpu(),
        _reference(scores.cpu(), lengths.cpu()),
    )


@pytest.mark.dsa_kpool_topk
@pytest.mark.parametrize("ragged", [False, True])
def test_kpool_topk_signed_zero_at_cutoff(selector, ragged):
    _require_gpu()
    negative = torch.full((512,), -0.0, dtype=torch.float32)
    positive = torch.zeros_like(negative)
    grouped = torch.cat((negative, positive))
    interleaved = torch.stack((positive, negative), dim=1).flatten()
    scores = torch.stack((grouped, interleaved))
    lengths = torch.full((2,), 1024, dtype=torch.int32)
    starts = None
    if ragged:
        starts = torch.full((2,), 17, dtype=torch.int32)
        prefix = torch.full((2, 17), float("nan"))
        scores = torch.cat((prefix, scores), dim=1)
    result = selector(
        scores.to(cfg.device),
        lengths.to(cfg.device),
        row_starts=None if starts is None else starts.to(cfg.device),
    )
    torch.testing.assert_close(
        result.cpu(), _reference(scores, lengths, starts)
    )


@pytest.mark.dsa_kpool_topk
@pytest.mark.parametrize("mapping", ["relative", "offset", "paged"])
def test_public_kpool_transform_matches_group_and_tail_contract(mapping):
    score = torch.zeros((3, 769), dtype=torch.float32)
    starts = torch.tensor([12, 17, 33], dtype=torch.int32)
    lengths = torch.tensor([2, 515, 0], dtype=torch.int32)
    sequences = lengths * 4 + torch.tensor([3, 0, 1], dtype=torch.int32)
    score[1, 17:532] = torch.arange(515).float() % 19 - 9
    offset = torch.tensor([3000, 4000, 5000], dtype=torch.int32)
    table = torch.arange(5 * 2200, dtype=torch.int32).reshape(5, 2200).flip(1)
    page_rows = torch.tensor([2, 4, 0], dtype=torch.int32)

    kwargs = {}
    if mapping == "offset":
        kwargs["topk_indices_offset"] = offset
    if mapping == "paged":
        kwargs.update(page_table=table, page_table_row_index=page_rows)
    result = gems.kpool_topk_transform(
        score,
        lengths,
        4,
        512 * 4,
        row_starts=starts,
        seq_lens=sequences,
        max_group_length=515,
        **kwargs,
    )
    expected = torch.full((3, 2051), -1, dtype=torch.int32)
    for row, (start, length, sequence) in enumerate(
        zip(starts, lengths, sequences)
    ):
        if length <= 512:
            groups = list(range(int(length)))
        else:
            groups = sorted(
                range(int(length)),
                key=lambda i: (-score[row, start + i].item(), i),
            )[:512]
        tokens = [group * 4 + i for group in groups for i in range(4)]
        tokens += [int(length) * 4 + i for i in range(int(sequence % 4))]
        if mapping == "paged":
            tokens = [table[page_rows[row], token].item() for token in tokens]
        elif mapping == "offset":
            tokens = [token + offset[row].item() for token in tokens]
        expected[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

from . import conftest as cfg

pytestmark = pytest.mark.dsa_kpool_topk


def _reference(
    scores,
    lengths,
    starts,
    seqlens,
    table=None,
    row_index=None,
    offsets=None,
    cutoff=512,
    width=520,
):
    return get_reference("kpool_topk_transform")(
        scores,
        lengths,
        4,
        cutoff * 4,
        page_table=table,
        topk_indices_offset=offsets,
        row_starts=starts,
        seq_lens=seqlens,
        page_table_row_index=row_index,
        max_group_length=width,
    )


@pytest.mark.parametrize("mode", ["raw", "offset", "paged", "indexed_page"])
@pytest.mark.parametrize("cutoff,width", [(256, 300), (512, 520)])
def test_kpool_public_transform_changed_graph_inputs(mode, cutoff, width):
    if cfg.device not in ("musa", "cuda"):
        pytest.skip("requires CUDA or MUSA Graph")
    device = torch.get_device_module(cfg.device)
    if not device.is_available():
        pytest.skip("requires an available GPU")
    scores = torch.arange(1100).remainder(47).float().repeat(2, 1)
    changed = scores.flip(1).neg()
    lengths = torch.tensor([4, width - 1], dtype=torch.int32)
    starts = torch.tensor([550, 560], dtype=torch.int32)
    seq = lengths * 4 + 3
    table = torch.arange(3 * 2300, dtype=torch.int32).view(3, 2300)
    rank = torch.tensor([2, 0], dtype=torch.int32)
    offsets = torch.tensor([10000, 20000], dtype=torch.int32)
    if mode == "paged":
        table = table[:2]
    elif mode != "indexed_page":
        table = None
    if mode != "indexed_page":
        rank = None
    if mode != "offset":
        offsets = None

    def move(x):
        return None if x is None else x.to(cfg.device)

    vals, counts, rows, ends = map(move, (scores, lengths, starts, seq))
    page, mapping, shift = map(move, (table, rank, offsets))
    operator = gems.get_op("kpool_topk_transform")
    assert operator is gems.kpool_topk_transform

    def fn():
        return operator(
            vals,
            counts,
            4,
            cutoff * 4,
            page_table=page,
            topk_indices_offset=shift,
            row_starts=rows,
            seq_lens=ends,
            page_table_row_index=mapping,
            max_group_length=width,
        )

    side = device.Stream()
    side.wait_stream(device.current_stream())
    graph = device.MUSAGraph() if cfg.device == "musa" else device.CUDAGraph()
    with device.stream(side):
        torch.testing.assert_close(
            fn().cpu(),
            _reference(
                scores,
                lengths,
                starts,
                seq,
                table,
                rank,
                offsets,
                cutoff,
                width,
            ),
        )
        with device.graph(graph, stream=side, capture_error_mode="relaxed"):
            out = fn()
        for value, count, start, tail in (
            (changed, lengths.flip(0), starts.flip(0), 1),
            (scores, lengths, starts, 2),
        ):
            absolute = count * 4 + tail
            vals.copy_(value)
            counts.copy_(count)
            rows.copy_(start)
            ends.copy_(absolute)
            out.fill_(-99)
            graph.replay()
            expect = _reference(
                value,
                count,
                start,
                absolute,
                table,
                rank,
                offsets,
                cutoff,
                width,
            )
            torch.testing.assert_close(out.cpu(), expect)
    device.current_stream().wait_stream(side)


@pytest.mark.parametrize("cutoff", [128, 160, 192, 224, 256, 512])
def test_kpool_transform_uses_registered_selector(cutoff, monkeypatch):
    if (
        cfg.device not in ("musa", "cuda")
        or not torch.get_device_module(cfg.device).is_available()
    ):
        pytest.skip("requires an available CUDA or MUSA GPU")
    width = cutoff + 44
    # Non-unit column stride and both short and long windows.
    score = torch.full((2, width * 2 + 22), -float("inf"))[:, ::2]
    starts = torch.tensor([1, 11], dtype=torch.int32)
    lengths = torch.tensor([2, width], dtype=torch.int32)
    score[1, 11:16] = torch.tensor([float("nan"), 0.0, -0.0, 1.0, 1.0])
    op = gems.get_op("kpool_topk_transform")
    get_op = gems.get_op
    provider = get_op("dsa_kpool_topk")
    if cfg.device == "musa":
        assert "_mthreads" in provider.__module__
    hits = []

    def select(scores, *args, **kwargs):
        assert scores.stride(1) == 1
        hits.append(provider.__module__)
        return provider(scores, *args, **kwargs)

    def resolve(name):
        return select if name == "dsa_kpool_topk" else get_op(name)

    monkeypatch.setattr(gems, "get_op", resolve)
    score_gpu = score.to(cfg.device)
    if score_gpu.stride(1) == 1:
        backing = torch.empty((2, score.shape[1] * 2), device=cfg.device)
        score_gpu = backing[:, ::2].copy_(score_gpu)
    result = op(
        score_gpu,
        lengths.to(cfg.device),
        4,
        cutoff * 4,
        row_starts=starts.to(cfg.device),
        max_group_length=width,
    )
    assert hits == [provider.__module__]
    expected = get_reference("kpool_topk_transform")(
        score,
        lengths,
        4,
        cutoff * 4,
        row_starts=starts,
        max_group_length=width,
    )
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

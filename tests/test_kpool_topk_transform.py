# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems

from . import conftest as cfg

pytestmark = pytest.mark.dsa_kpool_topk


def _reference(
    scores, lengths, starts, seqlens, table=None, row_index=None, offsets=None
):
    out = torch.full((len(lengths), 2051), -1, dtype=torch.int32)
    for row, length in enumerate(lengths.tolist()):
        start = 0 if starts is None else int(starts[row])
        if length <= 512:
            groups = list(range(length))
        else:
            local = scores[row, start : start + length]
            groups = local.argsort(descending=True, stable=True)[:512].tolist()
        tokens = [group * 4 + j for group in groups for j in range(4)]
        tokens.extend(range(length * 4, int(seqlens[row])))
        if table is not None:
            index = row if row_index is None else int(row_index[row])
            tokens = table[index, tokens].tolist()
        elif offsets is not None:
            tokens = [x + int(offsets[row]) for x in tokens]
        out[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    return out


@pytest.mark.parametrize("mode", ["raw", "offset", "paged", "indexed_page"])
def test_kpool_public_transform_changed_graph_inputs(mode):
    if cfg.device not in ("musa", "cuda"):
        pytest.skip("requires CUDA or MUSA Graph")
    device = torch.get_device_module(cfg.device)
    if not device.is_available():
        pytest.skip("requires an available GPU")
    scores = torch.arange(1100).remainder(47).float().repeat(2, 1)
    changed = scores.flip(1).neg()
    lengths = torch.tensor([4, 519], dtype=torch.int32)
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
            2048,
            page_table=page,
            topk_indices_offset=shift,
            row_starts=rows,
            seq_lens=ends,
            page_table_row_index=mapping,
            max_group_length=520,
        )

    side = device.Stream()
    side.wait_stream(device.current_stream())
    graph = device.MUSAGraph() if cfg.device == "musa" else device.CUDAGraph()
    with device.stream(side):
        torch.testing.assert_close(
            fn().cpu(),
            _reference(scores, lengths, starts, seq, table, rank, offsets),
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
                value, count, start, absolute, table, rank, offsets
            )
            torch.testing.assert_close(out.cpu(), expect)
    device.current_stream().wait_stream(side)

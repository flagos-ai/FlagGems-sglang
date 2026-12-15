# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

import flaggems_sglang as ops

pytestmark = pytest.mark.skipif(
    ops.vendor_name != "mthreads", reason="requires MP31"
)


def test_qsa_ragged_prefill_and_slot_decode():
    # Constant query gives exact equal probabilities even when an index
    # repeats.
    groups = 2
    offsets = torch.tensor([0, 5, 5, 12], device="musa", dtype=torch.int32)
    q = torch.zeros((12, 8 * groups, 256), device="musa", dtype=torch.bfloat16)
    k = torch.zeros((12, groups, 256), device="musa", dtype=q.dtype)
    v = (
        torch.arange(12 * groups, device="musa", dtype=torch.float32)
        .view(12, groups, 1)
        .expand_as(k)
        .contiguous()
        .bfloat16()
    )
    idx = torch.full((12, 35), -1, dtype=torch.int32, device="musa")
    source = idx.cpu()
    for begin, end in [(0, 5), (5, 12)]:
        for row in range(begin + 1, end):
            # Alternate representable quartets and duplicated non-quartet
            # selections.
            use = (
                list(range(row - begin + 1))
                if row % 2 == 0
                else [row - begin, 0, 0]
            )
            source[row, : len(use)] = torch.tensor(use)
    idx.copy_(source)

    def run():
        return ops.qsa_sparse_ragged_prefill(q, k, v, idx, offsets, 7)

    run()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out = run()
    for frame in range(2):
        if frame:
            source[4, :] = -1
            source[4, -2:] = 1
        idx.copy_(source)
        out.fill_(float("nan"))
        graph.replay()
        for begin, end in [(0, 5), (5, 12)]:
            for row in range(begin, end):
                ids = source[row]
                ids = ids[(ids >= 0) & (ids <= row - begin)].long()
                if ids.numel():
                    ref = (
                        v.cpu()[ids + begin].float().mean(0).bfloat16()
                    ).repeat_interleave(8, 0)
                else:
                    ref = torch.zeros_like(out[row].cpu())
                torch.testing.assert_close(
                    out[row].cpu(), ref, atol=0.125, rtol=0
                )
    slots = torch.tensor(
        [[6, 2, 2, 500], [-1, 1, 3, 4], [0, 1, 2, 3]],
        dtype=torch.int32,
        device="musa",
    )
    counts = torch.tensor([4, 0, 1], device="musa", dtype=torch.int32)

    def decode():
        return ops.qsa_sparse_slot_decode(q[:3], k, v, slots, counts)

    decode()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        dy = decode()
    for slot in (6, 7):
        slots[0, 0] = slot
        dy.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(
            dy[0].cpu(),
            v.cpu()[[slot, 2, 2]]
            .float()
            .mean(0)
            .bfloat16()
            .repeat_interleave(8, 0),
            atol=0.0625,
            rtol=0,
        )
        assert not torch.count_nonzero(dy[1])
        assert torch.equal(dy[2], v[0].repeat_interleave(8, 0))


@pytest.mark.parametrize("capacity,rows", [(513, 3), (8193, 1), (512, 0)])
def test_qsa_decode_indexer_ties_and_graph(capacity, rows):
    page = 16
    pages = (capacity + page - 1) // page
    # All scores tie. Valid groups must follow the original logical order.
    q = torch.ones((rows, 4, 16), device="musa", dtype=torch.bfloat16)
    k = torch.ones((pages, page, 1, 16), device="musa", dtype=q.dtype)
    table = torch.arange(
        pages - 1, -1, -1, device="musa", dtype=torch.int32
    ).repeat(rows, 1)
    live = torch.full((rows,), capacity, dtype=torch.int32, device="musa")
    pos = live * 4 + 1
    lengths = pos + 1

    def call():
        return ops.qsa_paged_decode_indexer(
            q, k, table, live, pos, lengths, capacity, 32, 4
        )

    out = call()
    assert out.shape == (rows, 35)
    if not rows:
        return
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out = call()
    for group_count in (capacity, 0, 2):
        live.fill_(group_count)
        pos.fill_(4 * group_count + 1)
        lengths.fill_(4 * group_count + 2)
        out.fill_(-99)
        graph.replay()
        ids = list(range(min(8, group_count) * 4)) + [
            4 * group_count,
            4 * group_count + 1,
        ]
        want = torch.tensor(
            ids + [-1] * (35 - len(ids)), dtype=torch.int32
        ).expand(rows, -1)
        assert torch.equal(out.cpu(), want)

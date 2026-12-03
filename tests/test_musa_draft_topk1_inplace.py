# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems

pytestmark = pytest.mark.skipif(gems.device != "musa", reason="MUSA operator")


@pytest.mark.parametrize(
    "width,dtype",
    [
        (127, torch.bfloat16),
        (2049, torch.float16),
        (19360, torch.float32),
        (155649, torch.bfloat16),
    ],
)
def test_draft_vocabulary_top1_graph(width, dtype):
    op = gems.get_op("draft_topk1_inplace")
    vocab = torch.empty((4, width * 2), device="musa", dtype=dtype)[:, ::2]
    state = torch.full((8,), -17, device="musa", dtype=torch.int32)
    positions = state[::2]
    vocab.zero_()
    op(vocab, positions)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        probabilities, indices = op(vocab, positions)
    for shift in (0, 29):
        logits = torch.full((4, width), float("-inf"), dtype=dtype)
        logits[1, 13 + shift] = logits[1, width - 1] = 7
        logits[2, 37 + shift] = logits[2, width - 1] = float("nan")
        logits[3, width - 1] = 11
        vocab.copy_(logits)
        positions.fill_(8 + shift)
        probabilities.zero_()
        indices.fill_(-42)
        graph.replay()
        torch.testing.assert_close(
            indices.cpu().flatten(),
            torch.tensor([0, 13 + shift, 37 + shift, width - 1]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            probabilities.cpu(), torch.ones(4, 1), rtol=0, atol=0
        )
        assert state.cpu().tolist() == [9 + shift, -17] * 4


def test_draft_vocabulary_without_position_state_and_empty():
    op = gems.get_op("draft_topk1_inplace")
    logits = torch.tensor(
        [[-float("inf"), -float("inf")], [1.0, 9.0]], device="musa"
    )
    probabilities, indices = op(logits)
    assert indices.cpu().tolist() == [[0], [1]]
    assert probabilities.cpu().tolist() == [[1.0], [1.0]]
    assert [value.shape for value in op(logits[:0])] == [(0, 1), (0, 1)]

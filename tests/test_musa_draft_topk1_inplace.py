# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang as gems
from flaggems_sglang.reference import get_reference

pytestmark = [
    pytest.mark.draft_topk1_inplace,
    pytest.mark.skipif(gems.device != "musa", reason="MUSA operator"),
]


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
        expected_state = torch.full((4,), 8 + shift, dtype=torch.int32)
        expected_probs, expected_ids = get_reference("draft_topk1_inplace")(
            logits, expected_state
        )
        torch.testing.assert_close(indices.cpu(), expected_ids)
        torch.testing.assert_close(probabilities.cpu(), expected_probs)
        assert state.cpu().tolist() == [9 + shift, -17] * 4
        torch.testing.assert_close(positions.cpu(), expected_state)


def test_draft_vocabulary_without_position_state_and_empty():
    op = gems.get_op("draft_topk1_inplace")
    logits = torch.tensor(
        [[-float("inf"), -float("inf")], [1.0, 9.0]], device="musa"
    )
    probabilities, indices = op(logits)
    assert indices.cpu().tolist() == [[0], [1]]
    assert probabilities.cpu().tolist() == [[1.0], [1.0]]
    assert [value.shape for value in op(logits[:0])] == [(0, 1), (0, 1)]


def test_draft_vocab_crosses_int32_element_offset():
    width, stride = 19360, 131072
    if torch.musa.mem_get_info()[0] < 7 * 1024**3:
        pytest.skip(
            "requires 7 GiB free for the large-stride boundary fixture"
        )
    source = torch.empty(
        (width - 1) * stride + 1, device="musa", dtype=torch.bfloat16
    )
    logits = source[::stride].view(1, width)
    expected_input = torch.zeros((1, width), dtype=torch.bfloat16)
    expected_input[0, 16383] = 1
    expected_input[0, 16384] = 2
    expected_input[0, -1] = 3
    logits.copy_(expected_input)
    p, indices = gems.get_op("draft_topk1_inplace")(logits)
    ref_p, ref_indices = get_reference("draft_topk1_inplace")(expected_input)
    torch.testing.assert_close(p.cpu(), ref_p)
    torch.testing.assert_close(indices.cpu(), ref_indices)

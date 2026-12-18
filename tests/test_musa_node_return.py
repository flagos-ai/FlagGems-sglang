# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires MUSA",
)
@pytest.mark.parametrize("rows", [0, 1, 33, 256, 511, 512])
def test_ordered_node_return_matches_rank_loop(rows):
    from flaggems_sglang.communication.node_return import (
        fold_node_return,
        plan_node_return,
        supports_node_return,
    )

    device = "musa"
    # Strided view, all-empty sources, sparse destinations and duplicate
    # logical routes collapsed to one contribution per source/destination.
    row = torch.arange(rows)
    peer = torch.arange(8)
    active = ((row[:, None] * 7 + peer) % 5 < 2) & (row[:, None] % 7 != 4)
    active[:, 3] = False
    mask = active.T.contiguous().to(device).T
    splits, packed, inverse = plan_node_return(mask)
    expected_splits = active.sum(0).tolist()
    expected_rows = active.T.nonzero(as_tuple=True)[1].contiguous()
    assert splits == expected_splits
    assert torch.equal(packed.cpu(), expected_rows)
    # FP32 order matters in the first column, and the next column exercises -0.
    columns = torch.tensor([2**26, -(2**26), 1, 0, -1, 3, -3, 8]).bfloat16()
    owners = active.T.nonzero(as_tuple=True)[0]
    returned = torch.empty((len(owners), 3), dtype=torch.bfloat16)
    returned[:, 0] = columns[owners]
    returned[:, 1] = -0.0
    returned[:, 2] = (expected_rows % 13 - 6).bfloat16()
    expected = torch.zeros((rows, 3), dtype=torch.float32)
    offset = 0
    for count in expected_splits:
        end = offset + count
        expected.index_add_(
            0, expected_rows[offset:end], returned[offset:end].float()
        )
        offset = end
    got = fold_node_return(returned.to(device), inverse).cpu()
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
    assert not supports_node_return(
        torch.empty((513, 8), device=device, dtype=torch.bool)
    )

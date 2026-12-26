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

from flaggems_sglang.communication.ordered_routes import (
    fold_ordered_routes,
    plan_ordered_routes,
)


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires MUSA",
)
def test_replica_does_not_change_logical_bf16_rounding():
    # Four logical owners, two experts each. Rank 1 has replicas of 0 and 4.
    device = "musa"
    placement = torch.tensor(
        [0, 1, 2, 0, 2, 4, 4, 5, 3, 6, 7, 1], device=device
    )
    ids = torch.tensor(
        [[0, 1, 4, -1], [3, 1, 4, -1], [3, 5, 4, -1], [-1, -1, -1, -1]],
        device=device,
        dtype=torch.int32,
    )
    weights = torch.ones_like(ids, dtype=torch.float32)
    plan = plan_ordered_routes(ids, weights, placement, 8, 2)
    # Down already produced a weighted BF16 value for each active slot.
    # 256+1 rounds to 256 at the original logical owner's boundary.
    values = torch.tensor(
        [
            [256, 1, -256, 0],
            [256, 1, -256, 0],
            [256, 1, -256, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.bfloat16,
        device=device,
    )
    active = plan.physical_ids >= 0
    grouped = torch.where(active, values.index_select(0, plan.source_rows), 0)
    reply = grouped.float().sum(1, keepdim=True).bfloat16()
    got = fold_ordered_routes(reply, plan).cpu()
    assert torch.equal(
        got, torch.tensor([[0], [0], [1], [0]], dtype=torch.bfloat16)
    )
    assert int(active.sum().item()) == int((ids >= 0).sum().item())
    # Row zero stays co-located. Row one is split across physical ranks.
    assert plan.source_rows.tolist().count(0) == 2
    assert plan.source_rows.tolist().count(1) == 3


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires MUSA",
)
def test_empty_owner_ordered_return():
    ids = torch.full((2, 2), -1, dtype=torch.int32, device="musa")
    placement = torch.arange(8, device=ids.device)
    plan = plan_ordered_routes(ids, ids.float(), placement, 8, 2)
    result = fold_ordered_routes(
        torch.empty((0, 13), dtype=torch.bfloat16, device=ids.device), plan
    )
    assert result.shape == (2, 13)
    assert torch.equal(
        result.cpu(), torch.zeros((2, 13), dtype=torch.bfloat16)
    )

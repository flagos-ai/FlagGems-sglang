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
@pytest.mark.parametrize(
    "rows,hidden_size,topk", [(0, 6, 4), (1, 130, 4), (33, 4098, 8)]
)
def test_unpack_bf16_routes(rows, hidden_size, topk):
    from flaggems_sglang.communication.node_dispatch import unpack_bf16

    rank, slots = 3, 17
    x = torch.arange(rows * hidden_size).reshape(rows, hidden_size).bfloat16()
    ids = ((torch.arange(rows * topk) % 35) + 42).reshape(rows, topk).int()
    weights = torch.arange(rows * topk).reshape(rows, topk).float()
    if rows:
        ids[0, 0] = rank * slots
        ids[0, 1] = -1
        weights[0, :2] = -0.0
    wire = torch.cat([t.view(torch.uint8) for t in (x, ids, weights)], dim=1)
    got_x, got_ids, got_weights = unpack_bf16(
        wire.to("musa"), hidden_size, topk, rank, slots
    )
    local = ids - rank * slots
    valid = (local >= 0) & (local < slots)
    expected_weights = torch.where(valid, weights, 0)
    assert torch.equal(got_x.cpu().view(torch.int16), x.view(torch.int16))
    assert torch.equal(got_ids.cpu(), torch.where(valid, local, -1))
    assert torch.equal(
        got_weights.cpu().view(torch.int32), expected_weights.view(torch.int32)
    )

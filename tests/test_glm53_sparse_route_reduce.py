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

import flaggems_sglang
from flaggems_sglang.reference import get_reference

from . import conftest as cfg

OP = "glm53_sparse_route_reduce"
pytestmark = [
    pytest.mark.glm53_sparse_route_reduce,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "hygon", reason="hygon operator"
    ),
]


@pytest.mark.parametrize("rows", [0, 1, 17, 64])
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_masked_reduce(rows, scale):
    g = torch.Generator().manual_seed(42)
    routes = (
        torch.randint(-16, 16, (rows, 8, 4096), generator=g) * 0.25
    ).bfloat16()
    ids = torch.randint(-1, 2, (rows, 8), generator=g, dtype=torch.int64)
    if rows:
        ids[0].fill_(-1)
    routes[ids < 0] = float("nan")
    out = torch.empty((rows, 4096), dtype=torch.bfloat16)
    expected = get_reference(OP)(routes, ids, out, scale=scale)
    actual = flaggems_sglang.get_op(OP)(
        routes.to(cfg.device),
        ids.to(cfg.device),
        torch.empty_like(out, device=cfg.device),
        scale=scale,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)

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

OP = "glm53_write_c8_kv_cache"
pytestmark = [
    pytest.mark.glm53_write_c8_kv_cache,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "ascend", reason="Ascend operator"
    ),
]


def _latent(rows):
    result = (
        (torch.arange(rows * 512).reshape(rows, 512) % 255) - 127
    ).bfloat16()
    # Give each group an exact amax and exercise different row scales.
    result[:, ::128] = 127
    result[::2].mul_(0.5)
    if rows:
        result[-1].zero_()
    return result


@pytest.mark.parametrize(
    "rows,slots,tile",
    [
        (0, [], 8),
        (1, [0], 8),
        (7, [0, 4], 4),
        (13, [21, 1], 8),
        (10, [24, -1, 12], 4),
        (9, [-1, 8], 8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_write_c8_cache(rows, slots, tile, dtype):
    latent = _latent(rows)
    bases = torch.tensor(slots, dtype=dtype)
    expected = torch.full((40, 656), -37, dtype=torch.int8)
    cache = expected.to(cfg.device)
    get_reference(OP)(latent, bases, expected, row_tile=tile)
    flaggems_sglang.glm53_write_c8_kv_cache(
        latent.to(cfg.device), bases.to(cfg.device), cache, row_tile=tile
    )
    torch.testing.assert_close(cache.cpu(), expected, atol=0, rtol=0)


def test_write_c8_replays_updated_slots():
    latent = _latent(9)
    bases = torch.tensor([0, 8, 16], device=cfg.device, dtype=torch.int32)
    cache = torch.empty((20, 656), dtype=torch.int8, device=cfg.device)
    latent_dev = latent.to(cfg.device)
    op = flaggems_sglang.glm53_write_c8_kv_cache
    op(latent_dev, bases, cache, row_tile=4)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op(latent_dev, bases, cache, row_tile=4)
    new_bases = torch.tensor([12, -1, 0], dtype=torch.int32)
    bases.copy_(new_bases)
    latent_dev.neg_()
    cache.fill_(42)
    graph.replay()
    expected = torch.full((20, 656), 42, dtype=torch.int8)
    get_reference(OP)(-latent, new_bases, expected, row_tile=4)
    torch.testing.assert_close(cache.cpu(), expected, atol=0, rtol=0)

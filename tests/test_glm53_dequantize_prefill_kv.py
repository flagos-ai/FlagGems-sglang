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

OP = "glm53_dequantize_prefill_kv"
pytestmark = [
    pytest.mark.glm53_dequantize_prefill_kv,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name != "hygon", reason="Hygon operator"
    ),
]


def _packed():
    payload = ((torch.arange(128 * 512).reshape(128, 512) % 13) - 6).float()
    packed = torch.empty((2, 64, 1, 528), dtype=torch.uint8)
    rows = packed.view(128, 528)
    rows[:, :512] = payload.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = (torch.arange(128)[:, None] % 4 + 1) * torch.tensor(
        [0.25, 0.5, 1.0, 2.0]
    )
    rows[:, 512:].view(torch.float32).copy_(scale)
    return packed.view(torch.float8_e4m3fn)


@pytest.mark.parametrize("tile_rows", [4, 8, 16])
@pytest.mark.parametrize("rows", [0, 1, 257])
def test_dequantize_prefill_kv(tile_rows, rows):
    packed = _packed()
    physical = (torch.arange(rows, dtype=torch.int32) * 7) % 128
    actual = flaggems_sglang.glm53_dequantize_prefill_kv(
        packed.to(cfg.device), physical.to(cfg.device), tile_rows=tile_rows
    )
    expected = get_reference(OP)(packed, physical)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("tile_rows", [4, 8, 16])
def test_dequantize_large_output_offsets(tile_rows):
    if torch.cuda.mem_get_info(cfg.device)[0] < 6 * 1024**3:
        pytest.skip("requires 6 GiB of free device memory")
    packed = _packed()
    rows = (1 << 22) + 16
    physical = (
        torch.arange(rows, dtype=torch.int32, device=cfg.device) * 7
    ) % 128
    actual = flaggems_sglang.glm53_dequantize_prefill_kv(
        packed.to(cfg.device), physical, tile_rows=tile_rows
    )
    # Check both sides of the signed 32-bit element-offset boundary.
    begin = (1 << 22) - 16
    expected = get_reference(OP)(packed, physical[begin:].cpu())
    torch.testing.assert_close(actual[begin:].cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("tile_rows", [4, 8, 16])
def test_dequantize_replays_updated_slots(tile_rows):
    packed = _packed()
    dev_packed = packed.to(cfg.device)
    physical = torch.arange(257, dtype=torch.int32, device=cfg.device) % 128
    op = flaggems_sglang.glm53_dequantize_prefill_kv
    op(dev_packed, physical, tile_rows=tile_rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = op(dev_packed, physical, tile_rows=tile_rows)
    physical.add_(37).remainder_(128)
    graph.replay()
    torch.testing.assert_close(
        actual.cpu(), get_reference(OP)(packed, physical.cpu()), atol=0, rtol=0
    )

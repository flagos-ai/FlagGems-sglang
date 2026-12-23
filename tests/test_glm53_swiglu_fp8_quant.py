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

OP = "glm53_swiglu_fp8_quant"
pytestmark = [
    pytest.mark.glm53_swiglu_fp8_quant,
    pytest.mark.skipif(
        flaggems_sglang.vendor_name not in ("hygon", "enflame"),
        reason="hygon operator",
    ),
]


@pytest.mark.parametrize("tile", [2, 8, 16])
@pytest.mark.parametrize("rows", [0, 11])
def test_masked_fp8(tile, rows):
    g = torch.Generator().manual_seed(37)
    values = (torch.randn(rows, 4096, generator=g) * 6).bfloat16()
    ids = torch.arange(rows, dtype=torch.int32) % 3 - 1
    if rows:
        values[1].zero_()
        values[ids < 0] = float("nan")
    actual = flaggems_sglang.get_op(OP)(
        values.to(cfg.device), ids.to(cfg.device), groups_per_program=tile
    )
    expected = get_reference(OP)(values, ids)
    mask = ids >= 0
    torch.testing.assert_close(
        actual[0].float().cpu()[mask],
        expected[0].float()[mask],
        atol=0.125,
        rtol=0.085,
    )
    torch.testing.assert_close(
        actual[1].cpu()[mask], expected[1][mask], atol=1e-5, rtol=1e-4
    )

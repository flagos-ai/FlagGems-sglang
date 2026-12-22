# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

from flaggems_sglang.ops.qwen4_hc_down_inject_silu import (
    qwen4_hc_down_inject_silu,
)
from flaggems_sglang.ops.qwen4_hc_scale_silu import qwen4_hc_scale_silu

from . import conftest as cfg


@pytest.mark.parametrize("rows", [0, 1, 4, 15, 16, 33, 64])
def test_qwen4_hc_down_inject_silu_accuracy(rows):
    torch.manual_seed(42 + rows)
    lowrank, hc_count, hidden = 128, 4, 10240
    normed = (
        torch.randn(rows, hidden, dtype=torch.bfloat16, device=cfg.device)
        * 0.05
    )
    weight = (
        torch.randn(
            lowrank + hc_count,
            hidden,
            dtype=torch.bfloat16,
            device=cfg.device,
        )
        * 0.05
    )

    act, inj = qwen4_hc_down_inject_silu(normed, weight, lowrank, hc_count)
    packed = torch.nn.functional.linear(normed, weight)
    down, inj_ref = packed.split([lowrank, hc_count], dim=-1)
    act_ref = qwen4_hc_scale_silu(down, hc_count)

    assert act.shape == (rows, lowrank)
    assert inj.shape == (rows, hc_count)
    assert act.dtype == torch.bfloat16
    assert inj.dtype == torch.bfloat16
    if rows > 0:
        torch.testing.assert_close(act, act_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(inj, inj_ref, atol=2e-2, rtol=2e-2)


def test_qwen4_hc_down_inject_silu_validation():
    normed = torch.zeros(4, 10240, dtype=torch.bfloat16, device=cfg.device)
    weight = torch.zeros(132, 10240, dtype=torch.bfloat16, device=cfg.device)
    with pytest.raises(ValueError, match="packed_weight shape"):
        qwen4_hc_down_inject_silu(normed, weight[:128], 128, 4)
    with pytest.raises(ValueError, match="divisible by 128"):
        qwen4_hc_down_inject_silu(
            normed[:, :100].contiguous(),
            weight[:, :100].contiguous(),
            128,
            4,
        )

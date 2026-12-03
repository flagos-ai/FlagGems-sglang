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

from ._glm53_fp8_moe import (
    EXPERTS,
    FP8,
    GROUP,
    HIDDEN,
    INNER,
    TOP_K,
    musa_ops,
    routing,
    sparse_projection,
)


def expected_output(values, ids, probabilities, expert_scale):
    scale = expert_scale[ids.clamp_min(0).long()]
    projection = (values[:, None] * scale).bfloat16().float()
    silu = (projection / (1 + (-projection).exp())).bfloat16().float()
    activated = (silu * projection).bfloat16().float()
    group_scale = activated.abs().clamp_min(1.0e-10) / 448
    quantized = (activated * group_scale.reciprocal()).clamp(-448, 448)
    down = quantized.to(FP8).float() * (group_scale * scale)
    routed = (down * probabilities).bfloat16().float().masked_fill(ids < 0, 0)
    total = torch.zeros(len(values))
    for slot in range(TOP_K):
        total += routed[:, slot]
    return (total * 2.5).bfloat16()


@pytest.mark.fp8_eager_prefill_moe
@pytest.mark.parametrize(
    "rows,all_local",
    [(1, False), (17, False), (257, False), (4097, False), (65536, True)],
)
def test_fp8_eager_prefill_moe(rows, all_local):
    make_workspace, op = musa_ops(
        "make_fp8_eager_prefill_moe_workspace", "fp8_eager_prefill_moe"
    )
    device = torch.device("musa")
    workspace = make_workspace(device, rows)
    if workspace is None:
        pytest.skip("Requires FlagTree MP31 TME and FP8 downcast support")
    gate, gate_scale, expert_scale = sparse_projection(HIDDEN, device)
    down, down_scale, _ = sparse_projection(INNER, device)
    activation = torch.zeros((rows, HIDDEN), dtype=torch.uint8, device=device)
    scale = torch.full((HIDDEN // GROUP, rows), 0.5, device=device).T
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    ids_buffer = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
    if rows == 257:
        ids_buffer.fill_(-1)
        ids_buffer[-1, -1] = EXPERTS
        out.fill_(19)
        with pytest.raises(ValueError, match="local expert ID out of range"):
            op(
                activation.view(FP8),
                gate,
                down,
                scale,
                gate_scale,
                down_scale,
                ids_buffer,
                torch.ones_like(ids_buffer, dtype=torch.float32),
                out,
                routed_scaling_factor=2.5,
                workspace=workspace,
            )
        assert (out == 19).all().item()
    shifts = (0,) if all_local else (0, 13, 0)
    for changed, shift in enumerate(shifts):
        ids, probabilities = routing(rows, shift=shift)
        if all_local:
            row = torch.arange(rows, dtype=torch.int32)[:, None]
            slot = torch.arange(TOP_K, dtype=torch.int32)[None, :]
            ids = (row + slot) % EXPERTS
        elif changed == 2:
            ids.fill_(-1)
        ids_buffer.copy_(ids)
        encoded = 184 if changed == 1 else 56  # -1 and 1
        activation[:, 0].fill_(encoded)
        result = op(
            activation.view(FP8),
            gate,
            down,
            scale,
            gate_scale,
            down_scale,
            ids_buffer,
            probabilities.to(device),
            out,
            routed_scaling_factor=2.5,
            workspace=workspace,
        )
        assert result is out
        value = torch.full((rows,), -0.5 if changed == 1 else 0.5)
        expected = expected_output(value, ids, probabilities, expert_scale)
        if all_local:
            assert workspace.post.item() * HIDDEN > 2**31
        for observed, target in zip(out.split(4096), expected.split(4096)):
            torch.testing.assert_close(
                observed.cpu(),
                target[:, None].expand_as(observed),
                rtol=0,
                atol=0,
            )


@pytest.mark.fp8_eager_prefill_moe
def test_filtered_swiglu_reference_materializes_silu_in_bf16():
    from flaggems_sglang.reference.fp8_eager_prefill_moe import _filtered_swiglu

    gate = torch.tensor([0.5, -0.5, 10.0, 12.0, -12.0])
    up = torch.tensor([0.75, -0.75, 10.0, 12.0, -12.0])
    silu_bf16 = torch.nn.functional.silu(gate.clamp(max=10.0)).bfloat16()
    expected = (silu_bf16.float() * up.clamp(-10.0, 10.0)).bfloat16()
    actual = _filtered_swiglu(gate, up)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0].item() == 0.232421875

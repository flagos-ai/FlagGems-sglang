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

from flaggems_sglang.reference import get_reference

from ._glm53_fp8_moe import (
    EXPERTS,
    FP8,
    GROUP,
    HIDDEN,
    INNER,
    TOP_K,
    musa_ops,
    replay_with_updates,
    routing,
    sparse_projection,
)


@pytest.mark.fp8_prefill_moe_plan
@pytest.mark.parametrize(
    "rows,down", [(256, False), (1024, True), (4096, False), (4096, True)]
)
def test_fp8_prefill_moe_plan(rows, down):
    make_plan, run = musa_ops(
        "fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan"
    )
    pytest.importorskip("triton.experimental.tle.language")
    width = INNER if down else HIDDEN
    count = rows * TOP_K if down else rows
    device = torch.device("musa")
    weight, weight_scale, expert_scale = sparse_projection(width, device)
    data = torch.zeros(
        (count, width),
        dtype=torch.bfloat16 if down else torch.uint8,
        device=device,
    )
    scale = (
        None
        if down
        else torch.full((count, width // GROUP), 0.5, device=device)
    )
    activation = data if down else data.view(FP8)
    ids, probabilities = routing(rows)
    ids_device = ids.to(device)
    weights = probabilities.to(device)
    out = torch.empty(
        (rows * TOP_K, HIDDEN), dtype=torch.bfloat16, device=device
    )
    plan, workspace = make_plan(
        activation,
        weight,
        scale,
        weight_scale,
        ids_device,
        weights,
        top_k=1 if down else TOP_K,
        mul_routed_weight=down,
    )
    assert workspace is not None

    def forward():
        run(plan, activation, scale, ids_device, weights, out)
        return out

    def step(index, graph, result):
        current, _ = routing(rows, shift=11 * index)
        ids_device.copy_(current)
        data[:, 0].fill_(
            (-0.5 if index else 0.5) if down else (184 if index else 56)
        )
        result.fill_(float("nan"))
        graph.replay()
        scale_values = expert_scale[current.clamp_min(0).long()]
        values = (-0.5 if index else 0.5) * scale_values
        if down:
            # Quant-pack applies the per-row scale before the routing weight.
            group_scale = torch.tensor(0.5, dtype=torch.float32) / 448
            dot = (-448 if index else 448) * (group_scale * scale_values)
            values = dot * probabilities
        expected = values.masked_fill(current < 0, 0).reshape(-1).bfloat16()
        torch.testing.assert_close(
            result.cpu(),
            expected[:, None].expand(-1, HIDDEN),
            rtol=0,
            atol=0,
        )

    replay_with_updates(forward, step)


@pytest.mark.fp8_prefill_moe_plan
@pytest.mark.parametrize(
    "rows,down",
    [(257, False), (1025, False), (3072, True), (4096, True), (4097, False)],
)
def test_dense_groups_and_dynamic_route_graph(rows, down):
    make_plan, run = musa_ops(
        "fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan"
    )
    pytest.importorskip("triton.experimental.tle.language")
    device = torch.device("musa")
    width = INNER if down else HIDDEN
    count = rows * TOP_K if down else rows
    weight = torch.empty((EXPERTS, HIDDEN, width), device=device, dtype=FP8)
    ng = torch.arange(HIDDEN, device=device)[:, None]
    kg = torch.arange(width, device=device)[None, :]
    for expert in (0, EXPERTS - 1):
        source = (((ng % 7) + (kg * (expert + 1)) % 13) % 7 - 3).float() * 0.5
        weight[expert].copy_(source.to(FP8))
    weight_scale = torch.full(
        (EXPERTS, HIDDEN // GROUP, width // GROUP), 0.125, device=device
    )
    weight_scale[:, 1::2, ::2] = 0.25
    weight_scale[:, ::2, 1::2] = 0.0625
    data = torch.zeros((count, width), dtype=torch.bfloat16, device=device)
    activation = data if down else data.to(FP8)
    scale = (
        None
        if down
        else torch.full((width // GROUP, count), 0.125, device=device).T
    )
    ids = torch.full((rows, TOP_K), -1, dtype=torch.int32, device=device)
    weights = torch.zeros((rows, TOP_K), dtype=torch.float32, device=device)
    out = torch.empty(
        (rows, TOP_K, HIDDEN), dtype=torch.bfloat16, device=device
    )
    top_k = 1 if down else TOP_K
    plan, _ = make_plan(
        activation,
        weight,
        scale,
        weight_scale,
        ids,
        weights,
        top_k=top_k,
        mul_routed_weight=down,
    )
    ref = get_reference("fp8_prefill_moe_plan")

    def forward():
        status = run(plan, activation, scale, ids, weights, out)
        return out, status

    def step(frame, graph, output):
        result, status = output
        ids.fill_(-1)
        if frame != 2:
            cases = (
                [(0, 0), (TOP_K + 7, EXPERTS - 1)]
                if frame == 0
                else [(2, EXPERTS - 1), ((rows - 1) * TOP_K, 0)]
            )
        else:
            cases = []
        if frame == 3:
            ids[0, 0] = EXPERTS
        values = (
            ((torch.arange(width, device=device) % 8) < 4)
            .float()
            .mul_(2)
            .sub_(1)
        )
        values *= 1 + torch.arange(width, device=device).div(
            GROUP, rounding_mode="floor"
        ).remainder(3)
        if frame == 1:
            values = -values.roll(17)
        routes = []
        for addr, expert in cases:
            ids.flatten()[addr] = expert
            data[addr // top_k] = values
            routes.append(
                (expert, torch.tensor([addr], dtype=torch.long, device=device))
            )
        if scale is not None:
            activation.copy_(data.to(FP8))
            scale[:, frame::3] = 0.0625
        weights.fill_(0.125 if frame != 1 else 0.25)
        result.fill_(float("nan"))
        graph.replay()
        assert status.item() == (1 if frame == 3 else 0)
        expected = ref(
            activation, scale, weight, weight_scale, routes, top_k, weights
        )
        torch.testing.assert_close(
            result.view_as(expected), expected, rtol=0, atol=0
        )

    replay_with_updates(forward, step, replays=4)


@pytest.mark.fp8_prefill_moe_plan
def test_invalid_bindings_do_not_launch(monkeypatch):
    make, run = musa_ops("fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan")
    pytest.importorskip("triton.experimental.tle.language")
    device = torch.device("musa")
    rows = 1025
    weight, w_scale, _ = sparse_projection(INNER, device)
    x = torch.zeros((rows * TOP_K, INNER), device=device, dtype=torch.bfloat16)
    ids = torch.zeros((rows, TOP_K), device=device, dtype=torch.int32)
    routing_weights = torch.zeros_like(ids, dtype=torch.float32)
    out = torch.full(
        (rows * TOP_K, HIDDEN), 7, device=device, dtype=torch.bfloat16
    )
    plan, workspace = make(
        x,
        weight,
        None,
        w_scale,
        ids,
        routing_weights,
        top_k=1,
        mul_routed_weight=True,
    )
    sibling, _ = make(
        x,
        weight,
        None,
        w_scale,
        ids,
        routing_weights,
        top_k=1,
        mul_routed_weight=True,
        workspace=workspace,
    )
    assert sibling.route_status.data_ptr() != plan.route_status.data_ptr()
    workspace.counts.fill_(61)
    mod = __import__(run.__module__, fromlist=["unused"])

    def unexpected(*args):
        pytest.fail("invalid tensor input reached device validation")

    candidate = __import__(
        f"{mod.__package__}._fp8_prefill_moe.moe_candidate",
        fromlist=["validate_local_experts"],
    )
    monkeypatch.setattr(candidate, "validate_local_experts", unexpected)
    for args in [
        (x[:-1], None, ids, routing_weights, out),
        (x.to(torch.float16), None, ids, routing_weights, out),
        (x, torch.ones(1, device=device), ids, routing_weights, out),
        (x, None, ids[:-1], routing_weights, out),
        (x, None, ids.cpu(), routing_weights, out),
        (x, None, ids, routing_weights.to(torch.float16), out),
        (x, None, ids, routing_weights, out[:, ::2]),
        (
            x,
            None,
            ids,
            routing_weights,
            torch.empty(
                (HIDDEN, rows * TOP_K), device=device, dtype=out.dtype
            ).T,
        ),
        (x, None, ids, routing_weights, out[:1]),
    ]:
        with pytest.raises(ValueError, match="do not match"):
            run(plan, *args)
        assert plan.C is None
        assert "topk_ids" not in plan.d
    assert torch.all(workspace.counts == 61).item()
    assert torch.all(out == 7).item()


@pytest.mark.fp8_prefill_moe_plan
def test_serial_workspace_rejects_insufficient_cross_recipe_expert_table():
    from types import SimpleNamespace

    from flaggems_sglang.runtime.backend._mthreads.ops._fp8_prefill_moe.serial_workspace import (
        SerialWorkspace,
    )

    workspace = SerialWorkspace(
        1024, [{"bm": 64, "family": "baseline"}], torch.device("cpu")
    )
    activation = torch.empty(0)
    routes = torch.empty(227 * 32, dtype=torch.int32)
    plan = SimpleNamespace(
        V=768 * 8, E=36, bm=32, routes=routes, d={"A": activation}
    )
    with pytest.raises(ValueError, match="workspace capacity"):
        workspace.bind(plan)
    assert plan.routes is routes
    assert not hasattr(plan, "counts")

    plan.bm = 64
    plan.routes = torch.empty(150 * 64, dtype=torch.int32)
    workspace.bind(plan)
    assert plan.experts.numel() == 150

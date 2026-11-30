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

import torch

__all__ = ["fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan"]

_GRAPH_ROWS = (256, 512, 768, 1024, 1536, 2048, 3072, 4096)


def _recipe(rows, down):
    if rows <= 768:
        return dict(family="tme", bm=32, bn=128, warps=4, grid=480)
    if rows == 4096:
        return dict(
            family="packed_pipeline", bm=128, bn=128, warps=16, grid=120
        )
    if rows == 3072 or (rows == 2048 and not down):
        return dict(
            family="packed",
            bm=128,
            bn=128,
            warps=16,
            grid=120,
            group=4 if down else 1,
        )
    return dict(family="packed", bm=64, bn=64, warps=4, grid=480)


def fp8_prefill_moe_plan(
    activation: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    *,
    top_k: int,
    mul_routed_weight: bool,
    workspace=None,
):
    """Prepare a qualified 36-expert prefill plan and caller-owned workspace."""
    down = mul_routed_weight
    rows = expert_ids.shape[0]
    width = 2048 if down else 4096
    dtype = torch.float8_e4m3fn
    group_count = width // 128
    activation_rows = rows * 8 if down else rows
    quant_pack = activation.dtype == torch.bfloat16
    if (
        rows not in _GRAPH_ROWS
        or activation.device.type != "musa"
        or "S5000" not in torch.musa.get_device_name(activation.device)
        or top_k != (1 if down else 8)
        or weight.dtype != dtype
        or weight.shape != (36, 4096, width)
        or expert_ids.shape != (rows, 8)
        or expert_ids.dtype != torch.int32
        or routing_weights.shape != expert_ids.shape
        or routing_weights.dtype != torch.float32
        or weight_scale.shape != (36, 32, group_count)
        or weight_scale.dtype != torch.float32
        or activation.shape != (activation_rows, width)
        or any(
            tensor.device != activation.device or not tensor.is_contiguous()
            for tensor in (
                activation,
                weight,
                weight_scale,
                expert_ids,
                routing_weights,
            )
        )
    ):
        return None
    recipe = _recipe(rows, down)
    if quant_pack:
        if not down or recipe["family"] == "tme" or scale is not None:
            return None
    elif (
        activation.dtype != dtype
        or scale is None
        or scale.dtype != torch.float32
        or scale.shape != (activation_rows, group_count)
        or scale.device != activation.device
    ):
        return None

    if workspace is None:
        from ._fp8_prefill_moe.serial_workspace import SerialWorkspace

        workspace = SerialWorkspace(
            rows,
            [_recipe(rows, False), _recipe(rows, True)],
            activation.device,
        )
    data = {
        "A": (
            workspace.packed[: activation.numel()].view(activation.shape)
            if quant_pack
            else activation
        ),
        "B": weight,
        "A_scale": (
            workspace.scales[: activation_rows * group_count].view(
                activation_rows, group_count
            )
            if quant_pack
            else scale
        ),
        "B_scale": weight_scale,
        "topk_ids": expert_ids,
        "topk_weights": routing_weights,
    }
    family = recipe.pop("family")
    if family == "tme":
        from ._fp8_prefill_moe.moe_tme import Plan
    elif family == "packed_pipeline":
        from ._fp8_prefill_moe.moe_pipeline_fused import Plan

        recipe["column_scales"] = False
    else:
        from ._fp8_prefill_moe.moe_packed_tme_scale_first import Plan

        recipe["column_scales"] = False
    plan = Plan(
        data, {"top_k": top_k, "mul_routed_weight": down}, tle=True, **recipe
    )
    workspace.bind(plan)
    plan.quant_pack = quant_pack
    _release_inputs(plan)
    return plan, workspace


def run_fp8_prefill_moe_plan(
    plan,
    activation: torch.Tensor,
    scale: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    out: torch.Tensor,
):
    """Refresh graph inputs while keeping immutable weights and scratch stable."""
    plan.d.update(topk_ids=expert_ids, topk_weights=routing_weights)
    plan.C = out.view(plan.V, plan.N)
    try:
        if plan.quant_pack:
            from ._fp8_prefill_moe.quant_pack_clear import quant_pack_clear

            plan.metadata()
            quant_pack_clear[(240,)](
                activation,
                expert_ids,
                plan.routes,
                plan.post,
                plan.PA,
                plan.PS,
                plan.C,
                plan.V,
                plan.PM,
                plan.K,
                plan.N,
                *plan.PS.stride(),
                240,
                32,
                num_warps=8,
                num_stages=1,
            )
            plan.compute()
        else:
            plan.d.update(A=activation, A_scale=scale)
            plan()
    finally:
        _release_inputs(plan)


def _release_inputs(plan):
    plan.C = None
    for name in ("A", "A_scale", "topk_ids", "topk_weights"):
        plan.d.pop(name, None)

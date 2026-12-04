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
import triton

__all__ = ["fp8_prefill_moe_plan", "run_fp8_prefill_moe_plan"]

_EXPERTS = 36
_TOP_K = 8
_OUTPUT_WIDTH = 4096
_INT32_LIMIT = 1 << 31


def _shape(tensor, shape, dtype, device, *, contiguous=True):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.layout == torch.strided
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.device == device
        and (not contiguous or tensor.is_contiguous())
    )


def _scale(tensor, shape, device):
    return _shape(tensor, shape, torch.float32, device, contiguous=False) and (
        sum((n - 1) * stride for n, stride in zip(shape, tensor.stride()))
        < _INT32_LIMIT
    )


def _storage(tensor):
    return tensor.untyped_storage().data_ptr()


def _check_plan_inputs(plan, activation, scale, ids, weights, out):
    device = plan.counts.device
    rows = plan.V // _TOP_K
    down = plan.meta["mul_routed_weight"]
    a_shape = (plan.V if down else rows, plan.K)
    a_dtype = torch.bfloat16 if plan.quant_pack else torch.float8_e4m3fn
    ids_shape = (rows, _TOP_K)
    # Accept either flat routes or the normal token/route output view.
    out_shapes = ((plan.V, plan.N), (rows, _TOP_K, plan.N))
    if (
        not _shape(activation, a_shape, a_dtype, device)
        or not _shape(ids, ids_shape, torch.int32, device)
        or not _shape(weights, ids_shape, torch.float32, device)
        or not any(_shape(out, x, torch.bfloat16, device) for x in out_shapes)
        or (
            scale is not None
            if plan.quant_pack
            else not _scale(scale, (a_shape[0], plan.K // 128), device)
        )
    ):
        raise ValueError("FP8 MoE launch tensors do not match the plan")
    inputs = (activation, ids, weights, scale, plan.d["B"], plan.d["B_scale"])
    scratch = {
        _storage(t)
        for t in vars(plan._serial_workspace_owner).values()
        if isinstance(t, torch.Tensor)
    }
    scratch.add(_storage(plan.route_status))
    if _storage(out) in scratch or any(
        t is not None
        and (_storage(t) in scratch or _storage(t) == _storage(out))
        for t in inputs
    ):
        raise ValueError("FP8 MoE tensors must not alias output or workspace")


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
    """Prepare a fixed-shape 36-expert projection on one MUSA device.

    Row counts can be chosen by the caller up to the signed offset and
    workspace bounds. Keep the weights and scratch alive through replay.
    """
    down = mul_routed_weight
    if expert_ids.ndim != 2 or activation.ndim != 2:
        return None
    rows = expert_ids.shape[0]
    width = 2048 if down else 4096
    dtype = torch.float8_e4m3fn
    group_count = width // 128
    activation_rows = rows * 8 if down else rows
    quant_pack = activation.dtype == torch.bfloat16
    recipe = _recipe(rows, down)
    cap = (
        triton.cdiv(
            rows * _TOP_K + _EXPERTS * (recipe["bm"] - 1), recipe["bm"]
        )
        * recipe["bm"]
    )
    if (
        rows <= 0
        or cap * _OUTPUT_WIDTH >= _INT32_LIMIT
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
    if quant_pack:
        if not down or recipe["family"] == "tme" or scale is not None:
            return None
    elif activation.dtype != dtype or not _scale(
        scale, (activation_rows, group_count), activation.device
    ):
        return None

    from ._fp8_prefill_moe.serial_workspace import SerialWorkspace

    if workspace is None:
        workspace = SerialWorkspace(
            rows,
            [_recipe(rows, False), _recipe(rows, True)],
            activation.device,
        )
    elif (
        not isinstance(workspace, SerialWorkspace)
        or workspace.routes.device != activation.device
        or workspace.max_routes < rows * _TOP_K
        or workspace.capacity < cap
        or workspace.experts_count != _EXPERTS
        or (recipe["family"] != "tme" and workspace.packed is None)
        or (
            recipe["family"] == "packed_pipeline"
            and workspace.partial_histogram is None
        )
    ):
        return None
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
    # Different layers can share scratch in one Graph. Keep status per plan,
    # so a later layer cannot clear an earlier layer's validation failure.
    plan.route_status = torch.empty_like(workspace.post)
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
    """Run with compatible tensors and disjoint storage on the plan device.

    A captured call returns a device status (0=OK, 1=invalid local ID).
    The caller must check it after replay, before using the result. A direct
    call checks the status and raises ValueError before launching projections.
    """
    _check_plan_inputs(
        plan, activation, scale, expert_ids, routing_weights, out
    )
    from ._fp8_prefill_moe.moe_candidate import validate_local_experts

    with torch.musa.device(activation.device):
        status = plan.route_status
        validate_local_experts(expert_ids, plan.E, status)
        if not torch.musa.is_current_stream_capturing() and status.item():
            raise ValueError("FP8 MoE local expert ID out of range")
        _run_checked_plan(
            plan, activation, scale, expert_ids, routing_weights, out
        )
        return status


def _run_checked_plan(
    plan, activation, scale, expert_ids, routing_weights, out
):
    try:
        plan.d.update(topk_ids=expert_ids, topk_weights=routing_weights)
        plan.C = out.view(plan.V, plan.N)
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

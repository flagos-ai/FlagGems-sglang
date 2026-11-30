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

"""Packed GLM FP8 expert layer for variable-row eager execution on S5000."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from ._fp8_prefill_moe.moe_candidate import (
    count_routes_eager,
    prefix_routes,
    route_experts,
    route_scatter_eager,
    validate_local_experts,
)
from ._fp8_prefill_moe.pack_activations import pack_activations_eager
from ._fp8_prefill_moe.serial_workspace import SerialWorkspace

__all__ = ["make_fp8_eager_prefill_moe_workspace", "fp8_eager_prefill_moe"]

_HIDDEN = 4096
_INNER = 2048
_EXPERTS = 36
_TOP_K = 8
_BM = 128
_BN = 64
_GRID = 480
_INT32_LIMIT = 1 << 31


def _packed_capacity(routes):
    return triton.cdiv(routes + _EXPERTS * (_BM - 1), _BM) * _BM


@triton.jit(do_not_specialize=["V"])
def _invert_packed_routes(routes, post, inverse, V, BM: tl.constexpr):
    block = tl.program_id(0)
    row = block * BM + tl.arange(0, BM)
    active = tl.load(post)
    route = tl.load(routes + row)
    tl.store(inverse + route, row, (row < active) & (route < V))


@triton.jit
def _combine_rows(
    partial,
    inverse,
    result,
    hidden: tl.constexpr,
    top_k: tl.constexpr,
    tile: tl.constexpr,
    scale: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    row = tl.program_id(0)
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    total = tl.zeros((tile,), dtype=tl.float32)
    for expert in tl.static_range(top_k):
        pos = tl.load(inverse + row * top_k + expert)
        if WIDE_OFFSETS:
            pos = pos.to(tl.int64)
        values = tl.load(partial + pos * hidden + col, pos >= 0, other=0)
        total += values.to(tl.float32)
    tl.store(result + row * hidden + col, (total * scale).to(tl.bfloat16))


class _Workspace(SerialWorkspace):
    def __init__(self, device, max_rows):
        super().__init__(max_rows, [{"family": "packed", "bm": _BM}], device)
        self._route_summary = torch.empty(2, dtype=torch.int32, device=device)
        self.post = self._route_summary[:1]
        self.route_status = self._route_summary[1:]
        self.inverse = torch.empty(
            self.max_routes, device=device, dtype=torch.int32
        )
        self.partial = torch.empty(
            (self.capacity, _HIDDEN), device=device, dtype=torch.bfloat16
        )

    def align(self, ids, routes, capacity):
        self.counts.zero_()
        self.cursor.zero_()
        self.routes[:capacity].fill_(routes)
        self.inverse[:routes].fill_(-1)
        count_routes_eager[(triton.cdiv(routes, 1024),)](
            ids, self.counts, routes, _EXPERTS, 1024, num_warps=4
        )
        prefix_routes[(1,)](
            self.counts, self.offsets, self.post, _EXPERTS, _BM, num_warps=4
        )
        route_scatter_eager[(triton.cdiv(routes, 256),)](
            ids,
            self.cursor,
            self.offsets,
            self.routes,
            routes,
            _EXPERTS,
            256,
            num_warps=4,
        )
        route_experts[(_EXPERTS,)](
            self.counts,
            self.offsets,
            self.expert_ids,
            _EXPERTS,
            _BM,
            256,
            num_warps=4,
        )
        _invert_packed_routes[(capacity // _BM,)](
            self.routes,
            self.post,
            self.inverse,
            routes,
            _BM,
            num_warps=4,
        )


def make_fp8_eager_prefill_moe_workspace(
    device: torch.device, max_rows: int = 16_384
):
    """Create scratch for one serial stream with the caller's forward-row budget."""
    if device.type != "musa" or "S5000" not in torch.musa.get_device_name(
        device
    ):
        return None
    # Routing metadata is int32. Leave room for the 1024-route histogram tile.
    if (
        max_rows <= 0
        or _packed_capacity(max_rows * _TOP_K) + 1024 >= _INT32_LIMIT
    ):
        return None
    try:
        from triton.backends.mthreads.compiler import MUSAOptions

        from ._fp8_prefill_moe import eager_kernels  # noqa: F401
    except ImportError:
        return None
    if (
        not {"tme_issue_warp", "fp8_downcast_burst4"}
        <= MUSAOptions.__dataclass_fields__.keys()
    ):
        return None
    return _Workspace(device, max_rows)


def fp8_eager_prefill_moe(
    activation: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    activation_scales: torch.Tensor,
    up_scales: torch.Tensor,
    down_scales: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    out: torch.Tensor,
    *,
    routed_scaling_factor: float,
    workspace: _Workspace,
) -> torch.Tensor:
    """Run the packed GLM layer, applying router weights before BF16 reduction.

    The workspace belongs to the caller and is reused only on one stream.
    Expert IDs are rank-local, with negative entries denoting remote routes.
    The FP8 activations are quantized by the caller using group size 128.
    """
    rows = activation.shape[0]
    v = rows * _TOP_K
    cap = _packed_capacity(v)
    fp8 = torch.float8_e4m3fn
    inputs = (
        (activation, (rows, _HIDDEN), fp8),
        (up_weight, (_EXPERTS, _HIDDEN, _HIDDEN), fp8),
        (down_weight, (_EXPERTS, _HIDDEN, _INNER), fp8),
        (up_scales, (_EXPERTS, _HIDDEN // 128, _HIDDEN // 128), torch.float32),
        (
            down_scales,
            (_EXPERTS, _HIDDEN // 128, _INNER // 128),
            torch.float32,
        ),
        (expert_ids, (rows, _TOP_K), torch.int32),
        (routing_weights, (rows, _TOP_K), torch.float32),
        (out, (rows, _HIDDEN), torch.bfloat16),
    )
    device = workspace.routes.device
    if (
        rows <= 0
        or v > workspace.max_routes
        or cap > workspace.capacity
        or not all(
            t.shape == shape
            and t.dtype == dtype
            and t.device == device
            and t.is_contiguous()
            for t, shape, dtype in inputs
        )
        or activation_scales.shape != (rows, _HIDDEN // 128)
        or activation_scales.dtype != torch.float32
        or activation_scales.device != device
    ):
        raise ValueError(
            "Unsupported packed GLM MoE layout or workspace capacity"
        )

    if any(
        t.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
        for t in (
            activation,
            up_weight,
            down_weight,
            activation_scales,
            up_scales,
            down_scales,
            expert_ids,
            routing_weights,
        )
    ) or any(
        isinstance(t, torch.Tensor)
        and t.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
        for t in vars(workspace).values()
    ):
        raise ValueError("FP8 MoE output must not alias inputs or workspace")
    with torch.musa.device(device):
        validate_local_experts(expert_ids, _EXPERTS, workspace.route_status)
        return _run_packed_layer(
            activation,
            up_weight,
            down_weight,
            activation_scales,
            up_scales,
            down_scales,
            expert_ids,
            routing_weights,
            out,
            routed_scaling_factor,
            workspace,
            rows,
            v,
            cap,
        )


def _run_packed_layer(
    activation,
    up_weight,
    down_weight,
    activation_scales,
    up_scales,
    down_scales,
    expert_ids,
    routing_weights,
    out,
    routed_scaling_factor,
    workspace,
    rows,
    v,
    cap,
):
    from ._fp8_prefill_moe.eager_kernels import (
        packed_down_tme_double_buffer,
        silu_groups,
    )

    packed_up = workspace.packed[: cap * _HIDDEN].view(cap, _HIDDEN)
    packed_up_scales = workspace.scales[: cap * (_HIDDEN // 128)].view(
        cap, _HIDDEN // 128
    )
    input_scale_offset = (rows - 1) * activation_scales.stride(0) + (
        _HIDDEN // 128 - 1
    ) * activation_scales.stride(1)
    wide_pack = max(cap * _HIDDEN - 1, input_scale_offset) >= _INT32_LIMIT
    workspace.align(expert_ids, v, cap)
    pack_activations_eager[(240,)](
        activation.view(torch.uint8),
        activation_scales,
        routing_weights,
        workspace.routes,
        workspace.post,
        workspace.skip,
        packed_up.view(torch.uint8),
        packed_up_scales,
        cap,
        v,
        *packed_up_scales.stride(),
        _HIDDEN,
        _TOP_K,
        *activation_scales.stride(),
        False,
        240,
        WIDE_OFFSETS=wide_pack,
        num_warps=4,
    )
    # Size the projection grids and SwiGLU pass to the padded local workload.
    active, invalid = workspace._route_summary.tolist()
    if invalid:
        raise ValueError("FP8 MoE local expert ID out of range")
    wide_projection = active * _HIDDEN > _INT32_LIMIT
    if active:
        gate_tile_n = 128
        gate_grid = min(_GRID, active // _BM * (_HIDDEN // gate_tile_n))
        packed_down_tme_double_buffer[(gate_grid,)](
            TensorDescriptor.from_tensor(packed_up, [_BM, 128]),
            TensorDescriptor.from_tensor(
                up_weight.view(-1, _HIDDEN), [gate_tile_n, 128]
            ),
            packed_up_scales,
            up_scales,
            routing_weights,
            workspace.routes,
            workspace.expert_ids,
            workspace.post,
            workspace.partial,
            _HIDDEN,
            _HIDDEN,
            v,
            *packed_up_scales.stride(),
            1,
            False,
            _BM,
            gate_tile_n,
            gate_grid,
            True,
            4,
            WIDE_OFFSETS=wide_projection,
            num_warps=8,
            num_stages=1,
            tme_issue_warp=True,
        )
        packed_down = workspace.packed[: cap * _INNER].view(cap, _INNER)
        packed_down_scales = workspace.scales[: cap * (_INNER // 128)].view(
            cap, _INNER // 128
        )
        silu_groups[(triton.cdiv(active, 2), 2)](
            workspace.partial,
            workspace.routes,
            packed_down,
            packed_down_scales,
            active,
            v,
            _INNER,
            2,
            8,
            True,
            WIDE_OFFSETS=wide_projection,
            num_warps=4,
            enable_fp_fusion=False,
            fp8_downcast_burst4=True,
        )
        grid = min(_GRID, active // _BM * (_HIDDEN // _BN))
        packed_down_tme_double_buffer[(grid,)](
            TensorDescriptor.from_tensor(packed_down, [_BM, 128]),
            TensorDescriptor.from_tensor(
                down_weight.view(-1, _INNER), [_BN, 128]
            ),
            packed_down_scales,
            down_scales,
            routing_weights,
            workspace.routes,
            workspace.expert_ids,
            workspace.post,
            workspace.partial,
            _INNER,
            _HIDDEN,
            v,
            *packed_down_scales.stride(),
            1,
            True,
            _BM,
            _BN,
            grid,
            True,
            1,
            WIDE_OFFSETS=wide_projection,
            num_warps=8,
            num_stages=1,
            tme_issue_warp=True,
        )
    _combine_rows[(rows, _HIDDEN // 256)](
        workspace.partial,
        workspace.inverse,
        out,
        _HIDDEN,
        _TOP_K,
        256,
        routed_scaling_factor,
        WIDE_OFFSETS=max(active, rows) * _HIDDEN > _INT32_LIMIT,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out

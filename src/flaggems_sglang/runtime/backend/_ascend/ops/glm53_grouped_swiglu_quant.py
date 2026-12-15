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

"""SwiGLU for packed Ascend expert rows with device-resident group lengths."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["glm53_grouped_swiglu_quant"]


@triton.jit(do_not_specialize=["capacity"])
def _grouped_swiglu(
    inputs,
    groups,
    output,
    scales,
    capacity,
    width: tl.constexpr,
    columns: tl.constexpr,
    experts: tl.constexpr,
    expert_block: tl.constexpr,
    programs: tl.constexpr,
    counts: tl.constexpr,
    quantize: tl.constexpr,
    do_limit: tl.constexpr,
    limit: tl.constexpr,
):
    if counts:
        ids = tl.arange(0, expert_block)
        active = tl.sum(tl.load(groups + ids, ids < experts, 0).to(tl.int32))
    else:
        active = tl.load(groups + experts - 1).to(tl.int32)
    active = tl.minimum(tl.maximum(active, 0), capacity)

    rows_per_program = tl.cdiv(active, programs)
    start = tl.program_id(0) * rows_per_program
    end = tl.minimum(start + rows_per_program, active)
    cols = tl.arange(0, columns)
    for row in range(start, end):
        offset = row * (2 * width) + cols
        gate = tl.load(inputs + offset, cols < width, 0).to(tl.float32)
        up = tl.load(inputs + offset + width, cols < width, 0).to(tl.float32)
        gate = gate * tl.sigmoid(gate)
        if do_limit:
            gate = tl.minimum(gate, limit)
            up = tl.maximum(tl.minimum(up, limit), -limit)
        value = gate * up
        if quantize:
            scale = tl.max(tl.abs(value), axis=0) / 127.0
            denominator = tl.where(scale > 0.0, scale, 1.0)
            value = tl.clamp(tl.floor(value / denominator + 0.5), -128, 127)
            tl.store(scales + row, scale)
        tl.store(
            output + row * width + cols,
            value.to(output.dtype.element_ty),
            cols < width,
        )


def glm53_grouped_swiglu_quant(
    x: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    need_quant: bool = True,
    do_limit: bool = False,
    limit: float = 7.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optionally clamped SwiGLU to the active packed expert rows.

    The group vector contains nonnegative counts (1) or cumulative ends (0).
    Only the active prefix of the output is defined. If quantization is
    requested, output is INT8 and each active row has one FP32 scale.
    Otherwise output keeps the input dtype and scales are unspecified.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or not x.is_contiguous()
    ):
        raise ValueError("expected a contiguous BF16 gate/up matrix on Ascend")
    rows, channels = x.shape
    width = channels // 2
    if channels % 2 or not 0 < width <= 8192:
        raise ValueError(
            "expected equally sized gate/up halves of width 1–8192"
        )
    if (
        group_list_type not in (0, 1)
        or group_list.ndim != 1
        or group_list.dtype not in (torch.int32, torch.int64)
        or group_list.device != x.device
        or not group_list.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous integer counts or ends on the input device"
        )
    experts = group_list.numel()
    out = x.new_empty(
        (rows, width), dtype=torch.int8 if need_quant else x.dtype
    )
    scales = x.new_empty((rows,), dtype=torch.float32)
    if rows and experts:
        programs = min(32, rows)
        with torch.npu.device(x.device):
            _grouped_swiglu[(programs,)](
                x,
                group_list,
                out,
                scales,
                rows,
                width,
                triton.next_power_of_2(width),
                experts,
                triton.next_power_of_2(experts),
                programs,
                group_list_type == 1,
                need_quant,
                do_limit,
                limit,
                enable_fp_fusion=False,
            )
    return out, scales

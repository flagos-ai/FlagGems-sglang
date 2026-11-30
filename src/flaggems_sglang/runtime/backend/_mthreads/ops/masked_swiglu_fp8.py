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

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["masked_swiglu_fp8"]


@triton.jit(do_not_specialize=["tokens"])
def _masked_swiglu_fp8(
    gate_up,
    active_rows,
    output,
    output_scale,
    tokens,
    hidden: tl.constexpr,
    limit: tl.constexpr,
    keep_fp32: tl.constexpr,
    tile_rows: tl.constexpr,
    tile_groups: tl.constexpr,
):
    expert = tl.program_id(2).to(tl.int64)
    first_row = tl.program_id(0) * tile_rows
    active = tl.minimum(tl.load(active_rows + expert), tokens)
    if first_row < active:
        row = first_row + tl.arange(0, tile_rows)
        col = tl.program_id(1) * (tile_groups * 128) + tl.arange(
            0, tile_groups * 128
        )
        valid_row = row < active
        valid = valid_row[:, None] & (col[None, :] < hidden)
        input_offset = (expert * tokens + row[:, None]) * (2 * hidden) + col[
            None, :
        ]
        gate = tl.load(gate_up + input_offset, valid, other=0.0).to(tl.float32)
        up = tl.load(gate_up + input_offset + hidden, valid, other=0.0).to(
            tl.float32
        )
        if limit is not None:
            bound = tl.full((), limit, tl.bfloat16).to(tl.float32)
            gate = tl.minimum(gate, bound)
            up = tl.clamp(up, -bound, bound)
        activated = gate * tl.sigmoid(gate) * up
        if not keep_fp32:
            activated = activated.to(tl.bfloat16).to(tl.float32)
        grouped = tl.reshape(activated, (tile_rows, tile_groups, 128))
        scale = tl.maximum(tl.max(tl.abs(grouped), axis=2), 1.0e-10) / 448.0
        quantized = tl.clamp(
            grouped * (1.0 / scale[:, :, None]), -448.0, 448.0
        )
        quantized = tl.reshape(quantized, (tile_rows, tile_groups * 128))
        output_offset = (expert * tokens + row[:, None]) * hidden + col[
            None, :
        ]
        tl.store(output + output_offset, quantized.to(tl.float8e4nv), valid)
        group = tl.program_id(1) * tile_groups + tl.arange(0, tile_groups)
        groups = hidden // 128
        scale_offset = (expert * groups + group[None, :]) * tokens + row[
            :, None
        ]
        tl.store(
            output_scale + scale_offset,
            scale,
            valid_row[:, None] & (group[None, :] < groups),
        )


def masked_swiglu_fp8(
    gate_up: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    swiglu_limit=None,
    keep_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize live EP rows, returning FP8 data and MN-major FP32 scales."""
    experts, tokens, width = gate_up.shape
    hidden = width // 2
    if (
        hidden == 0
        or width % 256
        or gate_up.dtype != torch.bfloat16
        or not gate_up.is_contiguous()
        or active_rows.shape != (experts,)
        or active_rows.dtype != torch.int32
        or active_rows.device != gate_up.device
        or not active_rows.is_contiguous()
    ):
        raise ValueError("Invalid masked SwiGLU FP8 inputs")
    output = torch.empty(
        (experts, tokens, hidden),
        dtype=torch.float8_e4m3fn,
        device=gate_up.device,
    )
    scale = torch.empty(
        (experts, hidden // 128, tokens),
        dtype=torch.float32,
        device=gate_up.device,
    )
    if experts and tokens:
        tile_groups = min(triton.next_power_of_2(hidden // 128), 16)
        grid = (
            triton.cdiv(tokens, 2),
            triton.cdiv(hidden, tile_groups * 128),
            experts,
        )
        _masked_swiglu_fp8[grid](
            gate_up,
            active_rows,
            output,
            scale,
            tokens,
            hidden,
            swiglu_limit,
            keep_fp32,
            2,
            tile_groups,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return output, scale.transpose(-1, -2)

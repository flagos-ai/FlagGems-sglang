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

"""GLM routed SwiGLU and FP8 quantization with the original BF16 rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _glm53_swiglu_quant(
    GateUp,
    ExpertIds,
    Quant,
    Scale,
    maximum,
    eps,
    groups_per_program: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(ExpertIds + row) >= 0:
        group = tl.program_id(1) * groups_per_program + tl.arange(
            0, groups_per_program
        )
        features = group[:, None] * 128 + tl.arange(0, 128)[None, :]
        source = GateUp + row * 4096 + features
        gate = tl.minimum(tl.load(source).to(tl.float32), 10.0)
        up = tl.clamp(tl.load(source + 2048).to(tl.float32), -10.0, 10.0)
        activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
        value = (activated * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(value), axis=1), eps)
        div_r = tl.div_rn(1.0, maximum)
        div_q = amax * div_r
        scale = tl.fma(tl.fma(-div_q, maximum, amax), div_r, div_q)
        inv = tl.div_rn(1.0, scale)
        one = tl.full([groups_per_program], 1.0, tl.float32)
        inv_fix = tl.fma(tl.fma(-inv, scale, one), inv, inv)
        encoded = tl.clamp(value * inv_fix[:, None], -maximum, maximum)
        tl.store(Quant + row * 2048 + features, encoded)
        tl.store(Scale + row * 16 + group, scale)


def glm53_swiglu_fp8_quant(gate_up, expert_ids, *, groups_per_program=8):
    """Return row-major E4M3FN and FP32 scales for the local routes.

    Negative expert IDs mark rows with unspecified output. Each live
    result keeps the BF16 activation and product rounding before FP8.
    """
    rows = gate_up.shape[0]
    if (
        gate_up.device.type not in ("cuda", "gcu")
        or gate_up.shape != (rows, 4096)
        or gate_up.dtype != torch.bfloat16
        or not gate_up.is_contiguous()
        or expert_ids.numel() != rows
        or expert_ids.device != gate_up.device
        or not expert_ids.is_contiguous()
        or expert_ids.dtype not in (torch.int32, torch.int64)
        or groups_per_program not in (1, 2, 4, 8, 16)
    ):
        raise ValueError("Expected BF16 GLM gate/up rows and local expert IDs")
    q = torch.empty(
        (rows, 2048), dtype=torch.float8_e4m3fn, device=gate_up.device
    )
    scale = torch.empty((rows, 16), dtype=torch.float32, device=gate_up.device)
    if rows:
        _glm53_swiglu_quant[(rows, 16 // groups_per_program)](
            gate_up,
            expert_ids,
            q,
            scale,
            448.0,
            1e-10,
            groups_per_program,
            num_warps=4,
        )
    return q, scale


__all__ = ["glm53_swiglu_fp8_quant"]

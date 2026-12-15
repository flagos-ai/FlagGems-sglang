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


def projection(activation, activation_scale, weight, weight_scale):
    """One expert, FP32 partial per K128, in increasing K order."""
    result = torch.zeros(
        (activation.shape[0], weight.shape[0]),
        dtype=torch.float32,
        device=activation.device,
    )
    for block in range(activation.shape[1] // 128):
        columns = slice(block * 128, (block + 1) * 128)
        partial = activation[:, columns].float() @ weight[:, columns].float().T
        scale = weight_scale[:, block].repeat_interleave(128)
        result = result + partial * (activation_scale[:, block, None] * scale)
    return result


def quantize(values, scale_floor=1e-10):
    groups = values.float().unflatten(-1, (-1, 128))
    scale = groups.abs().amax(-1).clamp_min(scale_floor) / 448.0
    # Return FP32 values rounded through FP8; some backends lack FP8 indexing.
    fp8 = (
        (groups * scale.reciprocal()[..., None])
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    return fp8.flatten(-2).float(), scale


def reference(
    activation, scale, weight, weight_scale, routes, top_k, routing_weights
):
    """Independent route projection. Routes is a tuple of (expert, flat IDs)."""
    result = torch.zeros(
        (routing_weights.numel(), weight.shape[1]),
        dtype=torch.bfloat16,
        device=activation.device,
    )
    for expert, route in routes:
        rows = route // top_k
        a = activation.float().index_select(0, rows)
        if scale is None:
            a, scales = quantize(a)
        else:
            scales = scale.index_select(0, rows)
        values = projection(a, scales, weight[expert], weight_scale[expert])
        if top_k == 1:
            values = (
                values
                * routing_weights.flatten().index_select(0, route)[:, None]
            )
        result.index_copy_(0, route, values.bfloat16())
    return result

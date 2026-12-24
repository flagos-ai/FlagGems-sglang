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

"""Reference for fused_moe_kernel_sequence (unquantized BF16 SiLU gated MoE).

Per-row rounding-faithful torch reference:
  gate/up projected in BF16, SiLU, gated product rounded to BF16,
  down projection, each expert contribution scaled and rounded to BF16,
  accumulated in FP32, final result rounded to BF16.

topk_ids may be float32 router scores in [0, 1) or integer expert ids.
"""

import torch


def _ids(topk_ids, num_experts):
    # Score -> expert-id mapping runs on CPU: tiny tensor, and device-side
    # float->int casts are unreliable on some NPU runtimes.
    dev = topk_ids.device
    cpu = topk_ids.detach().to("cpu")
    if not cpu.is_floating_point():
        return cpu.long().clamp(0, num_experts - 1).to(dev)
    return (
        (cpu.float().clamp(0.0, 1.0) * num_experts)
        .long()
        .clamp(0, num_experts - 1)
        .to(dev)
    )


def reference(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation="silu",
    is_gated=True,
    inplace=True,
    routed_scaling_factor=None,
):
    tokens, hidden = hidden_states.shape
    inter = w1.shape[1] // 2
    num_e = w1.shape[0]
    top_k = topk_ids.shape[1]
    ids = _ids(topk_ids, num_e)
    weights = topk_weights.to(torch.float32)
    dev = hidden_states.device

    out_f32 = torch.zeros(tokens, hidden, dtype=torch.float32, device=dev)
    for t in range(tokens):
        x = hidden_states[t].float()
        acc = torch.zeros(hidden, dtype=torch.float32, device=dev)
        for k in range(top_k):
            e = int(ids[t, k])
            wt = float(weights[t, k])
            gate = w1[e, :inter].float().mv(x).to(torch.bfloat16).float()
            up = w1[e, inter:].float().mv(x).to(torch.bfloat16).float()
            gated = (
                (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
            )
            down = w2[e].float().mv(gated)
            acc += (down * wt).to(torch.bfloat16).float()
        out_f32[t] = acc

    result = out_f32.to(torch.bfloat16)
    if routed_scaling_factor is not None:
        result = (result.float() * routed_scaling_factor).to(result.dtype)
    if inplace:
        hidden_states.copy_(result)
        return hidden_states
    return result

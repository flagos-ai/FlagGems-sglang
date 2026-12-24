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

"""topk — Triton biased sigmoid top-k routing (SGLang biased_topk_impl).

One program per token: load E scores (sigmoid of gating_output),
add correction_bias, select top-K via iterative argmax, gather weights
from unbiased scores, optionally renormalize.

Grid: (T,) — one program per token row.
BLOCK_E: compile-time constant = next power-of-two >= E.

num_warps is capped at 8 to stay within the MetaX C550 hard limit of
512 threads per program (warp_size=32 -> max 16 warps).
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_RENORMALIZE_SUM_EPSILON = 1e-20


@triton.jit
def _topk_kernel(
    gate_ptr,  # [T, E] float32
    bias_ptr,  # [E] float32 (dummy ptr when has_bias=False)
    tw_ptr,  # [T, K] float32 out: topk_weights
    tid_ptr,  # [T, K] int32  out: topk_ids
    sc_ptr,  # [T, E] float32 out: scores (sigmoid, unbiased)
    T,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    RENORM_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return

    offs = tl.arange(0, BLOCK_E)
    mask = offs < E

    gate = tl.load(gate_ptr + row * E + offs, mask=mask, other=-1e9)
    scores = tl.sigmoid(gate.to(tl.float32))

    if has_bias:
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        scores_for_choice = scores + bias
    else:
        scores_for_choice = scores

    scores_for_choice = tl.where(mask, scores_for_choice, -1e30)
    tl.store(sc_ptr + row * E + offs, scores, mask=mask)

    weight_sum = 0.0
    for k in tl.static_range(K):
        cur_id = tl.argmax(scores_for_choice, axis=0)
        cur_w = tl.sigmoid(tl.load(gate_ptr + row * E + cur_id).to(tl.float32))
        tl.store(tw_ptr + row * K + k, cur_w)
        tl.store(tid_ptr + row * K + k, cur_id.to(tl.int32))
        weight_sum += cur_w
        scores_for_choice = tl.where(offs == cur_id, -1e30, scores_for_choice)

    if renormalize:
        norm = weight_sum + RENORM_EPS
        for k in tl.static_range(K):
            w = tl.load(tw_ptr + row * K + k)
            tl.store(tw_ptr + row * K + k, (w / norm).to(tl.float32))


def topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (topk_weights [T,K] fp32, topk_ids [T,K] int32, scores [T,E] fp32)."""
    assert hidden_states.shape[0] == gating_output.shape[0]

    T, E = gating_output.shape
    K = topk

    gating_f = gating_output.float().contiguous()
    bias_f = (
        correction_bias.float().contiguous()
        if correction_bias is not None
        else None
    )

    BLOCK_E = triton.next_power_of_2(E)
    num_warps = min(8, max(1, BLOCK_E // 64))

    topk_weights = torch.empty(
        (T, K), dtype=torch.float32, device=gating_f.device
    )
    topk_ids = torch.empty((T, K), dtype=torch.int32, device=gating_f.device)
    scores = torch.empty((T, E), dtype=torch.float32, device=gating_f.device)

    _topk_kernel[(T,)](
        gating_f,
        bias_f if bias_f is not None else gating_f,
        topk_weights,
        topk_ids,
        scores,
        T,
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        renormalize=renormalize,
        has_bias=(correction_bias is not None),
        RENORM_EPS=_RENORMALIZE_SUM_EPSILON,
        num_warps=num_warps,
    )
    return topk_weights, topk_ids, scores


__all__ = ["topk"]

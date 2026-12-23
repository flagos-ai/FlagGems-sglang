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

"""Reference for SGLang biased_topk_impl (topk routing path).

  scores = sigmoid(gating_output)
  scores_for_choice = scores + correction_bias      (bias broadcast [E])
  topk_ids   = topk(scores_for_choice, k=topk)
  topk_weights = scores.gather(topk_ids)
  if renormalize: topk_weights /= (sum + eps)
  return topk_weights.float(), topk_ids.int32, scores.float()
"""

from typing import Optional, Tuple

import torch

_RENORMALIZE_SUM_EPSILON = 1e-20


def reference(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (topk_weights [T,K] fp32, topk_ids [T,K] int32, scores [T,E] fp32)."""
    assert hidden_states.shape[0] == gating_output.shape[0]

    scores = gating_output.sigmoid().float()

    if correction_bias is not None:
        scores_for_choice = scores + correction_bias.float().unsqueeze(0)
    else:
        scores_for_choice = scores

    _, topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=False)
    topk_weights = scores.gather(1, topk_ids)

    if renormalize:
        s = topk_weights.sum(dim=-1, keepdim=True, dtype=torch.float32)
        topk_weights = topk_weights / (s + _RENORMALIZE_SUM_EPSILON)

    return (
        topk_weights.to(torch.float32),
        topk_ids.to(torch.int32),
        scores,
    )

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

"""PyTorch reference for in-place add and RMSNorm."""

import torch


def reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update both tensors using the same FP32 residual sum."""
    residual_sum = x.float() + residual.float()
    inverse_rms = torch.rsqrt(
        residual_sum.square().mean(dim=-1, keepdim=True) + eps
    )
    normalized = (residual_sum * inverse_rms) * weight.float()
    residual.copy_(residual_sum)
    x.copy_(normalized)
    return x, residual

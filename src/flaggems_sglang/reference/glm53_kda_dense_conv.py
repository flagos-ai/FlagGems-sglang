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

"""Reference for a dense token-major causal convolution with state."""

import torch
import torch.nn.functional as F


def reference(x, weight, bias, conv_states, has_initial_state, cache_indices):
    history = conv_states.index_select(0, cache_indices.reshape(-1).long())[
        0
    ].T
    history = torch.where(has_initial_state.reshape(1, 1), history, 0)
    stream = torch.cat((history, x), dim=0).float()
    weights = weight.float()
    total = x.shape[0]
    value = sum(
        stream[lag : lag + total] * weights[:, lag] for lag in range(4)
    )
    if bias is not None:
        value = value + bias.float()
    output = F.silu(value.to(x.dtype).float()).to(x.dtype)
    conv_states.index_copy_(
        0, cache_indices.reshape(-1).long(), x[-3:].T[None]
    )
    return output

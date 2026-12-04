# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""PyTorch reference for the last cached token location of each request."""

import torch


def reference(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    valid_prefix = prefix_lens_tensor > 0
    # torch.where evaluates both branches: make inactive indices valid first.
    request_indices = torch.where(
        valid_prefix, req_pool_indices_tensor, 0
    ).long()
    token_columns = torch.where(valid_prefix, prefix_lens_tensor - 1, 0).long()
    last_locations = req_to_token[request_indices, token_columns].to(
        prefix_lens_tensor.dtype
    )
    return torch.where(valid_prefix, last_locations, -1)

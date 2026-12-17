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

"""Enflame-friendly reference for assign_draft_cache_locs_contiguous.

GCU aten::index rejects 2D advanced indexing on int32 tensors, so the rows are
selected with index_select and then gathered along the sequence dimension.
"""

import torch


def reference(
    req_pool_indices,
    req_to_token,
    seq_lens,
    out_cache_loc,
    topk,
    speculative_num_steps,
):
    out = out_cache_loc.clone()
    n = topk * speculative_num_steps
    columns = seq_lens[: req_pool_indices.numel(), None] + torch.arange(
        n, device=seq_lens.device
    )
    rows = torch.index_select(req_to_token, 0, req_pool_indices.long())
    values = torch.gather(rows, 1, columns.long())
    out[: values.numel()] = values.reshape(-1)
    return out


__all__ = ["reference"]

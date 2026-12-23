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


"""PyTorch reference for row-major Index K pool prefix gathering."""

import torch


def reference(
    pool,
    buf: torch.Tensor,
    page_indices: torch.Tensor,
    seq_len: int,
    k_out: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    if seq_len == 0:
        return
    slots_per_page = pool.slots_per_page
    page_count = (seq_len + slots_per_page - 1) // slots_per_page
    selected_pages = buf.index_select(0, page_indices[:page_count].long())
    key_bytes = slots_per_page * 128
    key_rows = selected_pages[:, :key_bytes].reshape(-1, 128)
    scale_bytes = selected_pages[:, key_bytes : key_bytes + slots_per_page * 4]
    # The packed scale is an FP32 bit pattern, with no numerical conversion.
    scales = scale_bytes.contiguous().view(torch.float32).reshape(-1)
    k_out[:seq_len].copy_(key_rows[:seq_len])
    scale_out[:seq_len].copy_(scales[:seq_len])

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

"""PyTorch correctness reference for the ragged K-pool layout."""

import torch


def reference(
    full_page_table,
    cu_pages_excl,
    ragged_pool_pages,
    cu_q_len_excl,
    ragged_q_len,
    pooled_seq_lens_expanded,
    slots_per_page,
    total_pool_pages,
    total_q,
):
    """Concatenate valid pages and expand each row's logical K interval.

    The supplied offsets are exclusive prefixes of the corresponding counts.
    All tensor operations and outputs stay on the input device.
    """
    device = full_page_table.device
    row_count = cu_pages_excl.shape[0]
    rows = torch.arange(row_count, device=device, dtype=torch.int64)
    pages = torch.empty(
        total_pool_pages, device=device, dtype=full_page_table.dtype
    )
    key_starts = torch.empty(total_q, device=device, dtype=torch.int32)
    if total_pool_pages:
        page_rows = torch.repeat_interleave(
            rows,
            ragged_pool_pages.to(torch.int64),
            output_size=total_pool_pages,
        )
        page_columns = torch.arange(
            total_pool_pages, device=device, dtype=torch.int64
        ) - cu_pages_excl[page_rows].to(torch.int64)
        pages = full_page_table[page_rows, page_columns]
    if total_q:
        query_rows = torch.repeat_interleave(
            rows, ragged_q_len.to(torch.int64), output_size=total_q
        )
        key_starts = (cu_pages_excl[query_rows] * slots_per_page).to(
            torch.int32
        )
    key_ends = key_starts + pooled_seq_lens_expanded
    return pages, key_starts, key_ends

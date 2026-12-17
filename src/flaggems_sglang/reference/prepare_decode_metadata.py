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

"""PyTorch correctness reference for NSA decode metadata."""

import torch


def reference(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    cache_lens: torch.Tensor,
    cu_lens: torch.Tensor,
    nsa_lens: torch.Tensor,
    nsa_cu_lens: torch.Tensor,
    expanded_lens: torch.Tensor,
    page_table: torch.Tensor,
    real_page_table: torch.Tensor | None,
    nsa_topk: int,
    kpool: int,
    page_size: int,
) -> None:
    """Fill decode buffers with PyTorch operations on the input device."""
    batch_size = req_indices.numel()
    if batch_size == 0:
        return
    table_width = page_table.shape[1]
    sequence_lengths = seq_lens[:batch_size].to(torch.int32)
    history_lengths = (
        torch.div(sequence_lengths, kpool, rounding_mode="floor") * kpool
    )
    nsa_lengths = (
        history_lengths.clamp(max=nsa_topk)
        + sequence_lengths
        - history_lengths
        if kpool > 1
        else sequence_lengths.clamp(max=nsa_topk)
    )
    cache_lens[:batch_size].copy_(sequence_lengths)
    expanded_lens[:batch_size].copy_(sequence_lengths)
    nsa_lens[:batch_size].copy_(nsa_lengths)
    cu_lens[0].zero_()
    nsa_cu_lens[0].zero_()
    cu_lens[1 : batch_size + 1].copy_(
        sequence_lengths.cumsum(0, dtype=torch.int32)
    )
    nsa_cu_lens[1 : batch_size + 1].copy_(
        nsa_lengths.cumsum(0, dtype=torch.int32)
    )
    columns = torch.arange(table_width, device=req_to_token.device)
    request_rows = req_to_token.index_select(0, req_indices.to(torch.int64))[
        :, :table_width
    ]
    token_slots = torch.where(
        columns[None, :] < sequence_lengths[:, None], request_rows, 0
    )
    page_table[:batch_size].copy_(token_slots)
    if real_page_table is not None:
        page_ids = torch.div(
            token_slots[:, ::page_size], page_size, rounding_mode="floor"
        )
        real_page_table[:batch_size].zero_()
        real_page_table[:batch_size, : page_ids.shape[1]].copy_(page_ids)


__all__ = ["reference"]

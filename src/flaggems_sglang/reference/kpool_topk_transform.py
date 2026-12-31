# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from .dsa_kpool_topk import reference as select_groups


def reference(
    score,
    lengths,
    kpool,
    topk,
    page_table=None,
    topk_indices_offset=None,
    row_starts=None,
    seq_lens=None,
    page_table_row_index=None,
    *,
    max_group_length=None,
):
    """Torch reference for the full selection, expansion, and mapping."""
    rows, backing = score.shape
    width = (
        backing if max_group_length is None else min(backing, max_group_length)
    )
    group_topk = topk // kpool
    tail_width = 0 if seq_lens is None else kpool - 1
    if rows == 0 or (page_table is not None and page_table.shape[1] == 0):
        return torch.full(
            (rows, topk + tail_width),
            -1,
            dtype=torch.int32,
            device=score.device,
        )

    group_ids = torch.arange(group_topk, device=score.device).expand(rows, -1)
    if width > group_topk:
        ranked = select_groups(
            score,
            lengths,
            row_starts=row_starts,
            max_group_length=width,
            group_topk=group_topk,
        )
        group_ids = torch.where(
            lengths[:, None] <= group_topk, group_ids, ranked
        )
    slots = torch.arange(kpool, device=score.device)
    history = (group_ids[:, :, None] * kpool + slots).flatten(1)
    history_mask = (group_ids >= 0) & (
        torch.arange(group_topk, device=score.device) < lengths[:, None]
    )
    history_mask = history_mask.repeat_interleave(kpool, dim=1)
    if seq_lens is not None:
        positions = torch.arange(topk + tail_width, device=score.device)
        hist_len = (
            lengths.to(torch.int64).clamp(max=group_topk)[:, None] * kpool
        )
        tail_pos = positions - hist_len
        hist_index = positions.clamp(max=topk - 1)
        is_main = tail_pos < 0
        tokens = torch.where(
            is_main,
            history[:, hist_index],
            lengths.to(torch.int64)[:, None] * kpool + tail_pos,
        )
        active = torch.where(
            is_main,
            history_mask[:, hist_index],
            tail_pos < seq_lens[:, None] % kpool,
        )
    else:
        tokens, active = history, history_mask
    if page_table is not None:
        tokens = tokens.masked_fill(~active, 0)
        if page_table_row_index is None:
            tokens = page_table.gather(1, tokens)
        else:
            tokens = page_table[page_table_row_index[:, None], tokens]
    elif topk_indices_offset is not None:
        tokens = tokens + topk_indices_offset[:, None]
    return tokens.masked_fill(~active, -1).to(torch.int32)

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""SGLang-compatible packed KPool selection and token-index transform."""

import torch

__all__ = ["kpool_topk_transform"]

_SUPPORTED_GROUP_TOPK = (128, 160, 192, 224, 256, 512)


def kpool_topk_transform(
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
    """Expand KPool groups to token IDs with optional KV slot mapping.

    Scores are window-relative to each row; row_starts gives optional score
    offsets. The caller supplies valid group counts/score windows and valid
    page-table rows/slots. With seq_lens, append the incomplete final group
    after selected history and leave remaining output entries as -1.
    Short histories retain chronological order, matching SGLang. On an
    accelerator, score windows that require selection are limited to 262,144
    groups.
    """
    from flaggems_sglang import get_op

    if (
        kpool <= 0
        or topk % kpool
        or topk // kpool not in _SUPPORTED_GROUP_TOPK
    ):
        raise ValueError("unsupported KPool group Top-K")
    if score.ndim != 2 or score.dtype != torch.float32:
        raise ValueError("KPool score must be a 2D float32 tensor")
    rows, backing = score.shape
    for tensor in (
        lengths,
        topk_indices_offset,
        row_starts,
        seq_lens,
        page_table_row_index,
    ):
        if tensor is not None and (
            tensor.shape != (rows,)
            or tensor.dtype != torch.int32
            or tensor.device != score.device
        ):
            raise ValueError("invalid KPool row metadata")
    if page_table is not None and (
        page_table.ndim != 2
        or page_table.device != score.device
        or page_table.dtype != torch.int32
        or (page_table_row_index is None and page_table.shape[0] != rows)
        or topk_indices_offset is not None
    ):
        raise ValueError("invalid KPool page table")
    if page_table is None and page_table_row_index is not None:
        raise ValueError("KPool page table row mapping requires a page table")
    tail_width = 0 if seq_lens is None else kpool - 1
    if rows == 0:
        return torch.empty(
            (0, topk + tail_width), dtype=torch.int32, device=score.device
        )
    width = (
        backing if max_group_length is None else min(backing, max_group_length)
    )
    if width < 0:
        raise ValueError("negative KPool window bound")

    if score.device.type == "cpu":
        from flaggems_sglang.reference import get_reference

        return get_reference("kpool_topk_transform")(
            score,
            lengths,
            kpool,
            topk,
            page_table=page_table,
            topk_indices_offset=topk_indices_offset,
            row_starts=row_starts,
            seq_lens=seq_lens,
            page_table_row_index=page_table_row_index,
            max_group_length=width,
        )

    group_topk = topk // kpool
    groups = None
    if width > group_topk:
        from flaggems_sglang.ops.dsa_kpool_topk import _MAX_GROUPS

        if width > _MAX_GROUPS:
            raise ValueError("KPool score window exceeds 262,144 groups")
        # Every selector returns the same stable ordering for its first 512
        # results. Smaller group quotas only consume that ordered prefix.
        if score.stride(1) != 1:
            score = score.contiguous()
        groups = get_op("dsa_kpool_topk")(
            score, lengths, row_starts=row_starts, max_group_length=width
        )
        if groups is None:
            raise NotImplementedError(
                "No KPool selector for this device layout"
            )
    columns = torch.arange(topk + tail_width, device=score.device)
    group_rank = columns // kpool
    lengths = lengths.to(torch.int64)[:, None]
    history = lengths.clamp(max=group_topk) * kpool
    if groups is None:
        group = group_rank
    else:
        chosen = groups[:, group_rank.clamp(max=group_topk - 1)]
        group = torch.where(lengths <= group_topk, group_rank, chosen)
    history_token = group * kpool + columns % kpool
    tail = 0 if seq_lens is None else seq_lens.to(torch.int64)[:, None] % kpool
    valid = columns < history + tail
    token = torch.where(
        columns < history, history_token, lengths * kpool + columns - history
    )
    if page_table is not None:
        if page_table.shape[1] == 0:
            return torch.full_like(token, -1, dtype=torch.int32)
        safe_token = token.masked_fill(~valid, 0)
        if page_table_row_index is None:
            mapped = torch.gather(page_table, 1, safe_token)
        else:
            # Gather only selected slots. Indexing the table by row first
            # would copy its full context-width rows on every decode step.
            mapped = page_table[page_table_row_index[:, None], safe_token]
    elif topk_indices_offset is not None:
        mapped = token + topk_indices_offset[:, None]
    else:
        mapped = token
    return mapped.masked_fill(~valid, -1).to(torch.int32)

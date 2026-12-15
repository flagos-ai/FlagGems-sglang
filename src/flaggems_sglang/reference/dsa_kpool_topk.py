# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(
    scores,
    lengths,
    *,
    row_starts=None,
    max_group_length=None,
    group_topk=512,
):
    """Stable score ordering with window-relative IDs and -1 padding."""
    rows, backing = scores.shape
    width = (
        backing if max_group_length is None else min(backing, max_group_length)
    )
    out = torch.full(
        (rows, group_topk), -1, dtype=torch.int32, device=scores.device
    )
    if width <= 0:
        return out
    cols = torch.arange(width, device=scores.device)
    valid = cols[None, :] < lengths[:, None]
    values = scores[:, :width]
    if row_starts is not None:
        starts = row_starts.to(torch.int64)[:, None]
        physical = starts + cols
        valid = valid & (starts >= 0) & (physical < backing)
        values = torch.gather(scores, 1, physical.masked_fill(~valid, 0))
    # Valid columns precede invalid columns. Stable sorting therefore keeps
    # valid -inf ahead of the padding sentinel.
    order = values.masked_fill(~valid, -torch.inf).argsort(
        dim=-1, descending=True, stable=True
    )[:, :group_topk]
    ids = order.to(torch.int32).masked_fill(~valid.gather(1, order), -1)
    out[:, : ids.shape[1]] = ids
    return out

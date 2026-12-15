# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(logits, positions=None):
    nan = logits.isnan()
    nan_indices = nan.to(torch.int64).argmax(dim=-1, keepdim=True)
    value_indices = logits.masked_fill(nan, float("-inf")).argmax(
        dim=-1, keepdim=True
    )
    indices = torch.where(
        nan.any(dim=-1, keepdim=True), nan_indices, value_indices
    )
    if positions is not None:
        positions.add_(1)
    return torch.ones_like(indices, dtype=torch.float32), indices

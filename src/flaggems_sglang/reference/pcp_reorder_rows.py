# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(
    source, output_rows, partitions, gather_index=None, *, reverse=False
):
    physical = output_rows if reverse else source.shape[0]
    logical = source.shape[0] if reverse else output_rows
    if gather_index is None:
        ranks = torch.arange(physical, dtype=torch.int64, device=source.device)
        gather_index = ranks.reshape(partitions, -1).T.flatten()[:logical]
    else:
        gather_index = gather_index.to(torch.int64)
    if not reverse:
        return source.index_select(0, gather_index)
    output = source.new_zeros((output_rows, source.shape[1]))
    output.index_copy_(0, gather_index, source)
    return output

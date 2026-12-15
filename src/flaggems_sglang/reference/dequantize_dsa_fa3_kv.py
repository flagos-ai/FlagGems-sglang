# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(
    cache, slots, *, output=None, dense_page_table=None, active_count=None
):
    """Decode packed FP8 values and FP32 scales using independent Torch ops."""
    capacity, _, packed_width = cache.shape
    width = {264: 256, 528: 512}[packed_width]
    slot_ids = slots.reshape(-1).long()
    count = slot_ids.numel()
    shape = (count, 1, width)
    if output is None:
        output = torch.empty(shape, dtype=torch.bfloat16, device=cache.device)
    rows = torch.arange(count, device=cache.device)
    if capacity:
        safe = slot_ids.clamp(0, capacity - 1)
        data = cache.view(torch.uint8).index_select(0, safe)[:, 0]
        values = (
            data[:, :width]
            .view(torch.float8_e4m3fn)
            .float()
            .reshape(count, width // 128, 128)
        )
        scales = data[:, width:].contiguous().view(torch.float32)
        values = (values * scales.unsqueeze(-1)).reshape(shape)
        values = torch.where((slot_ids < capacity)[:, None, None], values, 0)
    else:
        values = torch.zeros(shape, dtype=torch.bfloat16, device=cache.device)
    if active_count is None:
        output.copy_(values)
        if dense_page_table is not None:
            dense_page_table.copy_(rows.reshape_as(slots))
    else:
        live = rows < active_count
        output.copy_(
            torch.where(live[:, None, None], values.bfloat16(), output)
        )
        if dense_page_table is not None:
            dense_page_table.copy_(
                torch.where(
                    live.reshape_as(slots),
                    rows.reshape_as(slots),
                    dense_page_table,
                )
            )
    return output

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Independent oracle for the dense DSV4 logical-column selection."""

import math


def dsv4_prefill_topk_reference(scores, lengths, rows, slots, pages, raw, k):
    for values, length, dst in zip(
        scores.cpu().tolist(), lengths.cpu(), rows.cpu()
    ):
        columns = [
            i
            for i, value in enumerate(values[: int(length)])
            if not math.isnan(value)
        ]
        columns.sort(key=lambda i: (-values[i], i))
        selected = sorted(columns[:k])
        pages[dst, :k].fill_(-1)
        if raw is not None:
            raw[dst, :k].fill_(-1)
        for column, position in enumerate(selected):
            pages[dst, column] = slots[position]
            if raw is not None:
                raw[dst, column] = position


__all__ = ["dsv4_prefill_topk_reference"]

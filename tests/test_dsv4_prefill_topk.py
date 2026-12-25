# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference.dsv4_prefill_topk import (
    dsv4_prefill_topk_reference,
)


@pytest.mark.parametrize(
    "width,k,dtype,with_raw",
    [
        (4096, 1, torch.float32, True),
        (4097, 129, torch.bfloat16, False),
        (16385, 512, torch.float32, True),
        (32771, 511, torch.bfloat16, True),
    ],
)
def test_dsv4_prefill_topk(width, k, dtype, with_raw):
    if flaggems_sglang.vendor_name != "thead":
        pytest.skip("wide DSV4 prefill kernel is a T-Head specialization")
    select = flaggems_sglang.get_op("dsv4_prefill_topk")
    assert select is not None and "._thead." in select.__module__

    # Ties cross tiles. Causal masks include empty, short, and unaligned rows.
    cols = torch.arange(width, dtype=torch.int32)
    score = (cols.remainder(13) - 6).to(dtype).repeat(4, 1)
    score[2, 1] = float("nan")
    score[1, :7] = -float("inf")
    lengths = torch.tensor(
        [0, min(7, width), width - 1, width], dtype=torch.int32
    )
    rows = torch.tensor([5, 0, 2, 7], dtype=torch.int32)
    slots = 13 + 3 * cols

    backing = torch.full((8, 2 * k + 2), -7, dtype=torch.int32)
    reference = backing.clone()
    raw_reference = backing.clone() if with_raw else None
    dsv4_prefill_topk_reference(
        score,
        lengths,
        rows,
        slots,
        reference[:, ::2],
        raw_reference[:, ::2] if with_raw else None,
        k,
    )

    device = flaggems_sglang.device
    score_on_device = torch.empty((4, width + 13), device=device, dtype=dtype)[
        :, :width
    ]
    score_on_device.copy_(score)
    pages = backing.to(device)
    raw = backing.to(device) if with_raw else None
    args = (
        score_on_device,
        lengths.to(device),
        rows.to(device),
        slots.to(device),
        pages[:, ::2],
        raw[:, ::2] if with_raw else None,
        k,
    )
    assert flaggems_sglang.get_op("can_dsv4_prefill_topk")(*args)
    select(*args)
    torch.testing.assert_close(pages.cpu(), reference, rtol=0, atol=0)
    if with_raw:
        torch.testing.assert_close(raw.cpu(), raw_reference, rtol=0, atol=0)

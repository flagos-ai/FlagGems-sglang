# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch
import triton

import flaggems_sglang


@pytest.mark.parametrize("width", [4096, 16384, 32768])
def test_dsv4_prefill_topk_perf(width):
    if flaggems_sglang.vendor_name != "thead":
        pytest.skip("wide DSV4 prefill kernel is a T-Head specialization")
    device = flaggems_sglang.device
    queries, k = 4, 512
    scores = torch.rand((queries, width), dtype=torch.float32, device=device)
    lengths = torch.full((queries,), width, dtype=torch.int32, device=device)
    rows = torch.arange(queries, dtype=torch.int32, device=device)
    slots = torch.arange(width, dtype=torch.int32, device=device)
    pages = torch.empty((queries, k), dtype=torch.int32, device=device)
    raw = torch.empty_like(pages)
    select = flaggems_sglang.get_op("dsv4_prefill_topk")
    assert select is not None and "._thead." in select.__module__

    def native():
        indices = (
            torch.topk(scores, k, dim=1, sorted=False)
            .indices.sort(dim=1)
            .values
        )
        pages.copy_(slots[indices])
        raw.copy_(indices)

    def fused():
        select(scores, lengths, rows, slots, pages, raw, k)

    print(
        f"DSV4 dense topk {width=} native_ms={triton.testing.do_bench(native):.4f} "
        f"fused_ms={triton.testing.do_bench(fused):.4f}"
    )

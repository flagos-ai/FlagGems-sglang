# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent Torch oracle for the in-place SGLang KPool write plan."""

import torch


def reference(
    write_start,
    req_pool_indices,
    real_page_table,
    req_out,
    write_start_out,
    tail_logical_start_out,
    write_loc_out,
    pool_seqlens_per_q_out,
    seqlens_per_q_out,
    *,
    kpool,
    num_draft_tokens,
    index_page_size,
):
    bs = write_start.shape[0]
    if bs == 0:
        return
    n = num_draft_tokens
    count = (n + kpool - 1) // kpool
    assert write_loc_out.shape == (bs, count), write_loc_out.shape
    assert write_loc_out.stride(1) == 1, write_loc_out.stride()
    has_per_q = pool_seqlens_per_q_out is not None
    assert has_per_q == (
        seqlens_per_q_out is not None
    ), "pool_seqlens_per_q_out and seqlens_per_q_out must be both set or both None"

    # Use 64-bit Torch arithmetic and logical indexing, independent of the
    # Triton pointer arithmetic and static loops.
    ws = write_start.to(torch.int64)
    base = torch.div(ws, kpool, rounding_mode="floor")
    pools = base[:, None] + torch.arange(count, device=ws.device)
    columns = torch.div(pools, index_page_size, rounding_mode="floor") * kpool
    columns = columns.clamp(0, real_page_table.shape[1] - 1)
    pages = torch.gather(real_page_table[::n][:bs], 1, columns).to(torch.int64)
    locations = torch.div(
        pages, kpool, rounding_mode="floor"
    ) * index_page_size + pools.remainder(index_page_size)

    req_out[:bs].copy_(req_pool_indices)
    write_start_out[:bs].copy_(ws)
    tail_logical_start_out[:bs].copy_(base * kpool)
    write_loc_out.copy_(locations)
    if has_per_q:
        lengths = ws[:, None] + torch.arange(1, n + 1, device=ws.device)
        seqlens_per_q_out[: bs * n].copy_(lengths.reshape(-1))
        pool_seqlens_per_q_out[: bs * n].copy_(
            torch.div(lengths, kpool, rounding_mode="floor").reshape(-1)
        )

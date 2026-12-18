# SPDX-License-Identifier: Apache-2.0

"""Rank-local routing and combine stages in GLM-5.2's eight-rank ACE path."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens"])
def glm52_ace_route_bitmap_kernel(topk, bitmap, tokens, BLOCK_ROWS: tl.constexpr):
    token = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    peer = tl.arange(0, 8)
    words = tl.full((BLOCK_ROWS, 8), 0, tl.uint32)
    for slot in tl.static_range(8):
        expert = tl.load(topk + token * 8 + slot, token < tokens, -1)
        valid = (expert >= 0) & (expert < 256)
        destination = expert // 32
        bit = tl.full((BLOCK_ROWS,), 1, tl.uint32) << (expert & 31)
        first = (words == 0) & valid[:, None] & (destination[:, None] == peer[None, :])
        words = tl.where(first, bit[:, None], words)
    destination = bitmap + token[:, None] * 8 + peer[None, :]
    valid_rows = token[:, None] < tokens
    existing = tl.load(destination, valid_rows, 0).to(tl.uint32)
    tl.store(destination, existing | words, valid_rows)


@triton.jit
def glm52_ace_unpermute_sum_kernel(
    out, received, row_map, HIDDEN: tl.constexpr, BLOCK_HIDDEN: tl.constexpr,
):
    token = tl.program_id(1).to(tl.int64)
    columns = tl.program_id(0) * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    entries = tl.load(row_map + token * 256 + tl.arange(0, 256))

    # The routing stage marks at most one expert in each peer's group of 32.
    # Recover the existing ACE row IDs, preserving the gaps for absent peers.
    rows = tl.max(tl.reshape(entries, (8, 32)), axis=1).to(tl.int64)
    values = tl.load(
        received + rows[:, None] * HIDDEN + columns[None, :],
        (rows[:, None] >= 0) & (columns[None, :] < HIDDEN),
        0,
    )
    result = tl.sum(values.to(tl.float32), axis=0)
    tl.store(out + token * HIDDEN + columns, result, columns < HIDDEN)

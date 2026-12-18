# SPDX-License-Identifier: Apache-2.0
"""Device kernels for GLM-5.2 DeepEP EP8 layout and buffer reset."""

import triton
import triton.language as tl


@triton.jit
def _or(left, right):
    return left | right


@triton.jit
def glm52_ace_layout_clear_counts_kernel(rank_counts, expert_counts):
    expert = tl.arange(0, 256)
    tl.store(rank_counts + expert, 0, expert < 8)
    tl.store(expert_counts + expert, 0)


@triton.jit(do_not_specialize=["tokens"])
def glm52_ace_layout_counts_kernel(topk, rank_counts, expert_counts, membership, tokens, tile: tl.constexpr):
    row = tl.program_id(0) * tile + tl.arange(0, tile)
    slot = tl.arange(0, 8)
    rank = tl.arange(0, 8)
    route = tl.load(topk + row[:, None] * 8 + slot[None, :], row[:, None] < tokens, -1)
    valid = (0 <= route) & (route < 256)
    expert = tl.where(valid, route, 0).to(tl.int32)
    live_ranks = tl.reduce(tl.where(valid, 1 << (expert // 32), 0), 1, _or)
    belongs = (live_ranks[:, None] & (1 << rank[None, :])) != 0
    tl.store(membership + row[:, None] * 8 + rank[None, :], belongs, row[:, None] < tokens)
    tl.atomic_add(rank_counts + rank, tl.sum(belongs.to(tl.int32), axis=0), sem="relaxed")
    # An expert counts each route occurrence. Rank membership counts each token once.
    tl.atomic_add(expert_counts + expert, 1, valid, sem="relaxed")


@triton.jit(do_not_specialize=["length0", "length1"])
def glm52_ll_reset_buffer_kernel(buffer0, length0, buffer1, length1, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    tl.store(buffer0 + index, 0, index < length0)
    tl.store(buffer1 + index, 0, index < length1)

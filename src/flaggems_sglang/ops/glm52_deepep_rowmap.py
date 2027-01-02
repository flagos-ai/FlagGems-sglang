# SPDX-License-Identifier: Apache-2.0
"""ACE row-map stages for the packed GLM-5.2 DeepEP routing bitmap."""

import triton
import triton.language as tl


@triton.jit
def _expert_routes(bitmap, token_count, word_count, tile: tl.constexpr):
    expert = tl.program_id(0)
    block = tl.program_id(1)
    token = block * tile + tl.arange(0, tile)
    word = tl.load(bitmap + token * word_count + expert // 32, token < token_count, 0)
    return ((word.to(tl.uint32) >> (expert % 32)) & 1).to(tl.int32)


@triton.jit(do_not_specialize=["token_count", "word_count", "block_count"])
def glm52_ace_rowmap_pass1_kernel(bitmap, counts, token_count, word_count, block_count, tile: tl.constexpr):
    routes = _expert_routes(bitmap, token_count, word_count, tile)
    chunk = tl.program_id(0) * block_count + tl.program_id(1)
    tl.store(counts + chunk, tl.sum(routes, axis=0))


@triton.jit(do_not_specialize=["token_count", "expert_count", "word_count", "block_count"])
def glm52_ace_rowmap_pass2_kernel(
    bitmap, rows, prefix, token_count, expert_count, word_count, block_count, tile: tl.constexpr,
):
    expert = tl.program_id(0)
    block = tl.program_id(1)
    token = block * tile + tl.arange(0, tile)
    routes = _expert_routes(bitmap, token_count, word_count, tile)
    prior_rows = tl.load(prefix + expert * block_count + block)
    row_ids = tl.where(routes != 0, prior_rows + tl.cumsum(routes, axis=0) - 1, -1)
    tl.store(rows + token * expert_count + expert, row_ids, token < token_count)


@triton.jit(do_not_specialize=["size"])
def glm52_ace_workspace_scan_single_block_kernel(counts, prefix, size, tile: tl.constexpr):
    index = tl.arange(0, tile)
    values = tl.load(counts + index, index < size, 0)
    tl.store(prefix + index, tl.cumsum(values, axis=0) - values, index < size)


@triton.jit(do_not_specialize=["size"])
def glm52_ace_workspace_scan_block_sums_kernel(counts, prefix, block_sums, size, tile: tl.constexpr):
    block = tl.program_id(0)
    index = block * tile + tl.arange(0, tile)
    values = tl.load(counts + index, index < size, 0)
    tl.store(prefix + index, tl.cumsum(values, axis=0) - values, index < size)
    tl.store(block_sums + block, tl.sum(values, axis=0))


@triton.jit(do_not_specialize=["size"])
def glm52_ace_workspace_scan_add_block_prefix_kernel(prefix, block_prefix, size, tile: tl.constexpr):
    block = tl.program_id(0)
    if block > 0:
        index = block * tile + tl.arange(0, tile)
        mask = index < size
        values = tl.load(prefix + index, mask, 0)
        previous = tl.load(block_prefix + block)
        tl.store(prefix + index, values + previous, mask)

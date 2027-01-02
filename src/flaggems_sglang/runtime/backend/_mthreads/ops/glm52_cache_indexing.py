# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MUSA kernels for GLM-5.2 context-parallel and paged cache indexing."""

import torch
import triton
import triton.language as tl


@triton.jit
def _round_robin_q_lengths(
    seq_lens, rank_lens, row_indices, count: tl.constexpr,
    CP_SIZE: tl.constexpr, CP_RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    length = tl.load(seq_lens + row, row < count, other=0).to(tl.int64)
    end = tl.cumsum(length, axis=0)
    start = end - length
    phase = CP_SIZE - 1 - CP_RANK
    local_length = (end + phase) // CP_SIZE - (start + phase) // CP_SIZE
    keep = (row < count) & (local_length > 0)
    destination = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.store(rank_lens + destination, local_length, mask=keep)
    tl.store(row_indices + destination, row, mask=keep)


@triton.jit
def _write_request_slots(
    table, request_ids, prefix_ptrs, prefix_lens, seq_lens, extend_lens, slots,
    STRIDE: tl.constexpr, BATCH_BLOCK: tl.constexpr,
    TILE: tl.constexpr, GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, TILE)
    prior = tl.arange(0, BATCH_BLOCK)
    prior_lengths = tl.load(extend_lens + prior, prior < row, other=0)
    slot_start = tl.sum(prior_lengths.to(tl.int64), axis=0)
    request_id = tl.load(request_ids + row).to(tl.int64)
    prefix = tl.load(prefix_lens + row)
    length = tl.load(seq_lens + row)
    prefix_base = tl.load(prefix_ptrs + row).to(tl.pointer_type(tl.int64))

    for start in range(tl.program_id(1) * TILE, length, TILE * GROUPS):
        positions = start + lane
        in_prefix = positions < prefix
        old_slot = tl.load(prefix_base + positions, in_prefix, other=0)
        new_slot = tl.load(
            slots + slot_start + positions - prefix,
            (positions < length) & ~in_prefix, other=0,
        )
        tl.store(
            table + request_id * STRIDE + positions,
            tl.where(in_prefix, old_slot, new_slot),
            mask=positions < length,
        )


@triton.jit
def _decode_slots(
    seq_lens, last_slots, free_pages, result, count: tl.constexpr,
    PAGE_SIZE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    in_batch = row < count
    length = tl.load(seq_lens + row, in_batch, other=0)
    needs_page = in_batch & ((length - 1) % PAGE_SIZE == 0)
    page_index = tl.cumsum(needs_page.to(tl.int32), axis=0) - 1
    page = tl.load(free_pages + page_index, needs_page, other=0)
    last_slot = tl.load(last_slots + row, in_batch & ~needs_page, other=0)
    slot = tl.where(needs_page, page * PAGE_SIZE, last_slot.to(tl.int64) + 1)
    tl.store(result + row, slot, mask=in_batch)


@triton.jit
def _extend_slots(
    prefix_lens, seq_lens, last_slots, free_pages, result,
    BATCH_BLOCK: tl.constexpr, PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr, GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    prior = tl.arange(0, BATCH_BLOCK)
    previous_prefix = tl.load(prefix_lens + prior, prior < row, other=0)
    previous_seq = tl.load(seq_lens + prior, prior < row, other=0)
    slot_start = tl.sum((previous_seq - previous_prefix).to(tl.int64), axis=0)
    pages_before = (previous_prefix + PAGE_SIZE - 1) // PAGE_SIZE
    pages_after = (previous_seq + PAGE_SIZE - 1) // PAGE_SIZE
    page_start = tl.sum((pages_after - pages_before).to(tl.int64), axis=0)

    prefix = tl.load(prefix_lens + row)
    length = tl.load(seq_lens + row) - prefix
    last_slot = tl.load(last_slots + row).to(tl.int64)
    old_page_slots = (-prefix) & (PAGE_SIZE - 1)
    lane = tl.arange(0, TILE)
    for start in range(tl.program_id(1) * TILE, length, TILE * GROUPS):
        offset = start + lane
        new_offset = offset - old_page_slots
        new_page = new_offset >= 0
        valid = offset < length
        page = tl.load(
            free_pages + page_start + new_offset // PAGE_SIZE,
            valid & new_page, other=0,
        )
        slot = tl.where(
            new_page, page * PAGE_SIZE + new_offset % PAGE_SIZE, last_slot + 1 + offset,
        )
        tl.store(result + slot_start + offset, slot, mask=valid)


def nsa_cp_round_robin_split_q_seqs(seq_lens, rank_lens, row_indices, count, cp_size, cp_rank):
    with torch.musa.device(seq_lens.device):
        return _round_robin_q_lengths[(1,)](
            seq_lens, rank_lens, row_indices, count, cp_size, cp_rank,
            triton.next_power_of_2(count), num_warps=4,
        )


def _tile_groups(rows, tokens):
    tile = 256
    groups = max(1, min(16, triton.cdiv(tokens, rows * tile)))
    return tile, groups


def write_req_to_token_pool(table, request_ids, prefix_ptrs, prefix_lens, seq_lens,
                            extend_lens, slots, stride):
    rows = request_ids.numel()
    tile, groups = _tile_groups(rows, slots.numel())
    with torch.musa.device(table.device):
        return _write_request_slots[(rows, groups)](
            table, request_ids, prefix_ptrs, prefix_lens, seq_lens, extend_lens,
            slots, stride, triton.next_power_of_2(rows), tile, groups, num_warps=4,
        )


def alloc_decode_slots(seq_lens, last_slots, free_pages, result, batch_block, page_size):
    with torch.musa.device(seq_lens.device):
        return _decode_slots[(1,)](
            seq_lens, last_slots, free_pages, result, seq_lens.numel(), page_size,
            batch_block, num_warps=4,
        )


def alloc_extend_slots(prefix_lens, seq_lens, last_slots, free_pages, result,
                       batch_block, page_size):
    rows = seq_lens.numel()
    tile, groups = _tile_groups(rows, result.numel())
    with torch.musa.device(seq_lens.device):
        return _extend_slots[(rows, groups)](
            prefix_lens, seq_lens, last_slots, free_pages, result, batch_block,
            page_size, tile, groups, num_warps=4,
        )


__all__ = [
    "nsa_cp_round_robin_split_q_seqs", "write_req_to_token_pool",
    "alloc_decode_slots", "alloc_extend_slots",
]

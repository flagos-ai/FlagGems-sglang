# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import array

import torch
import triton
import triton.language as tl


@triton.jit
def _set_token_filter_kernel(
    mask_ptr,
    ids_ptr,
    p_ptr,
    n_words,
    n_tokens,
    batch_idx,
    RESET: tl.constexpr,
    RESET_VAL: tl.constexpr,
    IS_ALLOWED: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
    TID_BLOCK: tl.constexpr,
):
    # Bit-major int8 presence scratch per program; the scatter aliases the
    # later load, so both debug_barriers are required.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_words
    base = batch_idx * n_words
    w_lo = pid * BLOCK
    w_hi = w_lo + BLOCK
    slot_base = w_lo * 32
    adj = slot_base - w_lo
    slots = tl.arange(0, BLOCK * 32)
    tl.store(p_ptr + slot_base + slots, tl.zeros([BLOCK * 32], tl.int8))
    tl.debug_barrier()
    for i in range(0, n_tokens, TID_BLOCK):
        toffs = i + tl.arange(0, TID_BLOCK)
        tmask = toffs < n_tokens
        tid = tl.load(ids_ptr + toffs, mask=tmask, other=0)
        word = tid >> 5
        in_tile = tmask & (word >= w_lo) & (word < w_hi) & (word < n_words)
        slot = ((tid & 31) << SHIFT) + (tid >> 5)
        ones = tl.full([TID_BLOCK], 1, tl.int8)
        tl.store(p_ptr + adj + slot, ones, mask=in_tile)
    tl.debug_barrier()
    # 32-row tile loads reorder with the scatter at BLOCK=512; fold 8 rows.
    wb = tl.zeros([BLOCK], tl.int32)
    for c0 in tl.static_range(0, 32, 8):
        cs = c0 * BLOCK + tl.arange(0, 8 * BLOCK)
        pf = tl.load(p_ptr + slot_base + cs).to(tl.int32)
        p2 = tl.reshape(pf, (8, BLOCK))
        sh = tl.arange(0, 8) + c0
        wb = wb | tl.sum(p2 << sh[:, None], axis=0)
    if IS_ALLOWED:
        if RESET:
            val = tl.full([BLOCK], RESET_VAL, tl.int32) | wb
            tl.store(mask_ptr + base + offs, val, mask=m)
        else:
            orig = tl.load(mask_ptr + base + offs, mask=m, other=0)
            tl.store(mask_ptr + base + offs, orig | wb, mask=m)
    else:
        if RESET:
            val = tl.full([BLOCK], RESET_VAL, tl.int32) & ~wb
            tl.store(mask_ptr + base + offs, val, mask=m)
        else:
            orig = tl.load(mask_ptr + base + offs, mask=m, other=0)
            tl.store(mask_ptr + base + offs, orig & ~wb, mask=m)


@triton.jit(
    do_not_specialize=[
        "t0",
        "t1",
        "t2",
        "t3",
        "t4",
        "t5",
        "t6",
        "t7",
        "t8",
        "t9",
        "t10",
        "t11",
        "t12",
        "t13",
        "t14",
        "t15",
    ]
)
def _set_token_filter_small_kernel(
    mask_ptr,
    n_words,
    batch_idx,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    t8,
    t9,
    t10,
    t11,
    t12,
    t13,
    t14,
    t15,
    RESET: tl.constexpr,
    RESET_VAL: tl.constexpr,
    IS_ALLOWED: tl.constexpr,
    BLOCK: tl.constexpr,
    NTOK: tl.constexpr,
):
    # Small-token-count arm: the ids arrive as scalar kernel arguments, so
    # the launch needs neither an H2D copy nor any pointer read (measured
    # 4.1 vs 7.3 us at n=16). do_not_specialize keeps varying token values
    # from recompiling the kernel.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_words
    base = batch_idx * n_words
    wb = tl.zeros([BLOCK], tl.int32)
    if NTOK > 0:
        wb = wb | tl.where(offs == (t0 >> 5), (1 << (t0 & 31)).to(tl.int32), 0)
    if NTOK > 1:
        wb = wb | tl.where(offs == (t1 >> 5), (1 << (t1 & 31)).to(tl.int32), 0)
    if NTOK > 2:
        wb = wb | tl.where(offs == (t2 >> 5), (1 << (t2 & 31)).to(tl.int32), 0)
    if NTOK > 3:
        wb = wb | tl.where(offs == (t3 >> 5), (1 << (t3 & 31)).to(tl.int32), 0)
    if NTOK > 4:
        wb = wb | tl.where(offs == (t4 >> 5), (1 << (t4 & 31)).to(tl.int32), 0)
    if NTOK > 5:
        wb = wb | tl.where(offs == (t5 >> 5), (1 << (t5 & 31)).to(tl.int32), 0)
    if NTOK > 6:
        wb = wb | tl.where(offs == (t6 >> 5), (1 << (t6 & 31)).to(tl.int32), 0)
    if NTOK > 7:
        wb = wb | tl.where(offs == (t7 >> 5), (1 << (t7 & 31)).to(tl.int32), 0)
    if NTOK > 8:
        wb = wb | tl.where(offs == (t8 >> 5), (1 << (t8 & 31)).to(tl.int32), 0)
    if NTOK > 9:
        wb = wb | tl.where(offs == (t9 >> 5), (1 << (t9 & 31)).to(tl.int32), 0)
    if NTOK > 10:
        wb = wb | tl.where(
            offs == (t10 >> 5), (1 << (t10 & 31)).to(tl.int32), 0
        )
    if NTOK > 11:
        wb = wb | tl.where(
            offs == (t11 >> 5), (1 << (t11 & 31)).to(tl.int32), 0
        )
    if NTOK > 12:
        wb = wb | tl.where(
            offs == (t12 >> 5), (1 << (t12 & 31)).to(tl.int32), 0
        )
    if NTOK > 13:
        wb = wb | tl.where(
            offs == (t13 >> 5), (1 << (t13 & 31)).to(tl.int32), 0
        )
    if NTOK > 14:
        wb = wb | tl.where(
            offs == (t14 >> 5), (1 << (t14 & 31)).to(tl.int32), 0
        )
    if NTOK > 15:
        wb = wb | tl.where(
            offs == (t15 >> 5), (1 << (t15 & 31)).to(tl.int32), 0
        )
    if IS_ALLOWED:
        if RESET:
            val = tl.full([BLOCK], RESET_VAL, tl.int32) | wb
            tl.store(mask_ptr + base + offs, val, mask=m)
        else:
            orig = tl.load(mask_ptr + base + offs, mask=m, other=0)
            tl.store(mask_ptr + base + offs, orig | wb, mask=m)
    else:
        if RESET:
            val = tl.full([BLOCK], RESET_VAL, tl.int32) & ~wb
            tl.store(mask_ptr + base + offs, val, mask=m)
        else:
            orig = tl.load(mask_ptr + base + offs, mask=m, other=0)
            tl.store(mask_ptr + base + offs, orig & ~wb, mask=m)


def _stage_ids(token_ids, device):
    # Host -> pinned -> device staging. Zero-copy reads of pinned memory
    # serialize per program on GCU (measured +0.7~2 us per program for every
    # extra program scanning the ids), while device-resident ids keep the
    # scan flat (~3 us) at any grid. The async H2D copy is a memcpy, not a
    # kernel launch, so the single-kernel contract is preserved.
    packed = array.array("i", token_ids)
    cpu = torch.frombuffer(memoryview(packed), dtype=torch.int32)
    pinned = torch.empty(len(token_ids), dtype=torch.int32, pin_memory=True)
    pinned.copy_(cpu)
    device_ids = torch.empty(len(token_ids), dtype=torch.int32, device=device)
    device_ids.copy_(pinned, non_blocking=True)
    return device_ids


def _pick_block(n_words):
    # Grid sizing for the presence kernel: each program zeroes/reads a
    # BLOCK*32-slot scratch region and scans every token. Measured optimum at
    # n_words=1024 is BLOCK=128 (grid 8, single wave); the flat-read lowering
    # is pathological below BLOCK=128 (70-101us at 32/64) while the
    # per-program scratch traffic dominates above 512, so clamp there.
    block = triton.next_power_of_2(max(1, (n_words + 7) // 8))
    return max(128, min(512, block))


def set_token_filter(
    vocab_mask, token_ids, batch_idx, is_allowed, reset_vocab_mask
):
    if not vocab_mask.is_contiguous():
        vocab_mask = vocab_mask.contiguous()
    batch, n_words = vocab_mask.shape
    if n_words == 0:
        return vocab_mask

    if batch_idx < 0:
        batch_idx += batch

    n_tokens = len(token_ids)
    reset = bool(reset_vocab_mask)
    reset_val = 0 if is_allowed else -1
    allowed = bool(is_allowed)

    if n_tokens <= 16:
        if n_tokens == 0 and not reset:
            return vocab_mask
        block = 256
        if n_words > block * 65535:
            block = triton.next_power_of_2(triton.cdiv(n_words, 65535))
        grid = (triton.cdiv(n_words, block),)
        toks = list(token_ids) + [0] * (16 - n_tokens)
        _set_token_filter_small_kernel[grid](
            vocab_mask,
            n_words,
            batch_idx,
            *toks,
            RESET=reset,
            RESET_VAL=reset_val,
            IS_ALLOWED=allowed,
            BLOCK=block,
            NTOK=n_tokens,
            num_warps=1,
        )
        return vocab_mask

    block = _pick_block(n_words)
    grid = (triton.cdiv(n_words, block),)
    ids_dev = _stage_ids(token_ids, vocab_mask.device)
    presence = torch.empty(
        grid[0] * block * 32, dtype=torch.int8, device=vocab_mask.device
    )

    tid_block = 1024
    if n_tokens <= 32:
        tid_block = 32
    elif n_tokens <= 64:
        tid_block = 64
    elif n_tokens <= 256:
        tid_block = 256

    _set_token_filter_kernel[grid](
        vocab_mask,
        ids_dev,
        presence,
        n_words,
        n_tokens,
        batch_idx,
        RESET=reset,
        RESET_VAL=reset_val,
        IS_ALLOWED=allowed,
        BLOCK=block,
        SHIFT=block.bit_length() - 1,
        TID_BLOCK=tid_block,
        num_warps=1,
    )
    return vocab_mask


__all__ = ["set_token_filter"]

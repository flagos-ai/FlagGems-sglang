# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""qwen4_qsa_topk; SGLang layout and rounding contract.

Extracted from the validated Qwen3.8 SGLang baseline; includes a MUSA-Graph-safe
Triton radix-select Top-K kernel for unordered sparse QSA block selection.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_cols", "stride_row", "out_stride"])
def _radix_topk_kernel(
    logits_ptr,
    starts_ptr,
    ends_ptr,
    out_ptr,
    stride_row,
    out_stride,
    num_cols,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.maximum(tl.load(starts_ptr + row).to(tl.int32), 0)
    end = tl.minimum(tl.load(ends_ptr + row).to(tl.int32), num_cols)
    length = tl.maximum(end - start, 0)

    if length <= K:
        offs_k = tl.arange(0, K)
        vals = tl.where(offs_k < length, offs_k, -1).to(tl.int32)
        tl.store(out_ptr + row * out_stride + offs_k, vals)
        return

    prefix = tl.full((), 0, dtype=tl.uint32)
    remaining = tl.full((), K, dtype=tl.int32)
    active = tl.full((), 1, dtype=tl.int32)
    final_mask = tl.full((), 0xFFFFFFFF, dtype=tl.uint32)
    bins = tl.arange(0, 256)
    row_base = logits_ptr + row * stride_row

    for p in tl.static_range(0, 4):
        if active != 0:
            shift = 24 - 8 * p
            prefix_mask = tl.full(
                (), ~(0xFFFFFFFF >> (8 * p)) & 0xFFFFFFFF, dtype=tl.uint32
            )
            hist = tl.zeros((256,), dtype=tl.int32)
            pos = 0
            while pos < length:
                offs = pos + tl.arange(0, BLOCK)
                m = offs < length
                x = tl.load(
                    row_base + start + offs, mask=m, other=-float("inf")
                ).to(tl.float32)
                x = tl.where(x == x, x, -float("inf"))
                bits = x.to(tl.uint32, bitcast=True)
                sign_neg = (bits & 0x80000000) != 0
                u = tl.where(sign_neg, ~bits, bits ^ 0x80000000)
                in_bucket = m & ((u & prefix_mask) == prefix)
                b = ((u >> shift) & 0xFF).to(tl.int32)
                b_safe = tl.where(in_bucket, b, 0)
                h_chunk = tl.histogram(b_safe, 256)
                invalid_cnt = tl.sum((~in_bucket).to(tl.int32), axis=0)
                h_chunk = tl.where(bins == 0, h_chunk - invalid_cnt, h_chunk)
                hist += h_chunk
                pos += BLOCK
            total = tl.sum(hist, axis=0)
            cs = tl.cumsum(hist, axis=0)
            ge_count = total - cs + hist
            chosen_bin = tl.max(
                tl.where(ge_count >= remaining, bins, -1), axis=0
            )
            chosen_bin = tl.maximum(chosen_bin, 0)
            strictly_greater = tl.sum(
                tl.where(bins > chosen_bin, hist, 0), axis=0
            )
            chosen_cnt = tl.sum(tl.where(bins == chosen_bin, hist, 0), axis=0)
            remaining -= strictly_greater
            prefix = prefix | (chosen_bin.to(tl.uint32) << shift)
            # Every element in the pivot bin fits in the remaining output slots.
            if chosen_cnt == remaining:
                active = tl.full((), 0, dtype=tl.int32)
                final_mask = tl.full(
                    (),
                    (~((1 << (24 - 8 * p)) - 1)) & 0xFFFFFFFF,
                    dtype=tl.uint32,
                )

    write_pos = tl.full((), 0, dtype=tl.int32)
    tie_left = remaining
    pos = 0
    while pos < length:
        offs = pos + tl.arange(0, BLOCK)
        m = offs < length
        x = tl.load(row_base + start + offs, mask=m, other=-float("inf")).to(
            tl.float32
        )
        x = tl.where(x == x, x, -float("inf"))
        bits = x.to(tl.uint32, bitcast=True)
        sign_neg = (bits & 0x80000000) != 0
        u = tl.where(sign_neg, ~bits, bits ^ 0x80000000)
        u_cmp = u & final_mask
        gt = m & (u_cmp > prefix)
        eq = m & (u_cmp == prefix)
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0)
        take_eq = eq & (eq_rank <= tie_left)
        take = gt | take_eq
        take_cnt = tl.sum(take.to(tl.int32), axis=0)
        if take_cnt > 0:
            slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(
                out_ptr + row * out_stride + slot,
                offs.to(tl.int32),
                mask=take & (slot < K),
            )
            write_pos += take_cnt
            tie_left -= tl.sum(take_eq.to(tl.int32), axis=0)
        pos += BLOCK


@triton.jit(do_not_specialize=["num_cols", "stride_row", "out_stride"])
def _radix_topk_bf16_kernel(
    logits_ptr,
    starts_ptr,
    ends_ptr,
    out_ptr,
    stride_row,
    out_stride,
    num_cols,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """2-pass 8-bit BF16 radix-select Top-K with masked histogram for long prefill."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.maximum(tl.load(starts_ptr + row).to(tl.int32), 0)
    end = tl.minimum(tl.load(ends_ptr + row).to(tl.int32), num_cols)
    length = tl.maximum(end - start, 0)

    if length <= K:
        offs_k = tl.arange(0, K)
        vals = tl.where(offs_k < length, offs_k, -1).to(tl.int32)
        tl.store(out_ptr + row * out_stride + offs_k, vals)
        return

    prefix = tl.full((), 0, dtype=tl.uint32)
    remaining = tl.full((), K, dtype=tl.int32)
    active = tl.full((), 1, dtype=tl.int32)
    final_mask = tl.full((), 0xFFFF, dtype=tl.uint32)
    bins = tl.arange(0, 256)
    row_base = logits_ptr + row * stride_row

    for p in tl.static_range(0, 2):
        if active != 0:
            shift = 8 - 8 * p
            prefix_mask = tl.full(
                (), (0xFF00 if p == 1 else 0), dtype=tl.uint32
            )
            hist = tl.zeros((256,), dtype=tl.int32)
            pos = 0
            while pos < length:
                offs = pos + tl.arange(0, BLOCK)
                m = offs < length
                x = tl.load(
                    row_base + start + offs, mask=m, other=-float("inf")
                )
                x_f32 = x.to(tl.bfloat16).to(tl.float32)
                x_f32 = tl.where(x_f32 == x_f32, x_f32, -float("inf"))
                bits = (x_f32.to(tl.uint32, bitcast=True) >> 16) & 0xFFFF
                sign_neg = (bits & 0x8000) != 0
                u = tl.where(sign_neg, (~bits) & 0xFFFF, bits ^ 0x8000)
                in_bucket = m & ((u & prefix_mask) == prefix)
                b = ((u >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(b, 256, mask=in_bucket)
                pos += BLOCK
            total = tl.sum(hist, axis=0)
            cs = tl.cumsum(hist, axis=0)
            ge_count = total - cs + hist
            chosen_bin = tl.max(
                tl.where(ge_count >= remaining, bins, -1), axis=0
            )
            chosen_bin = tl.maximum(chosen_bin, 0)
            strictly_greater = tl.sum(
                tl.where(bins > chosen_bin, hist, 0), axis=0
            )
            chosen_cnt = tl.sum(tl.where(bins == chosen_bin, hist, 0), axis=0)
            remaining -= strictly_greater
            prefix = prefix | (chosen_bin.to(tl.uint32) << shift)
            if chosen_cnt == remaining:
                active = tl.full((), 0, dtype=tl.int32)
                final_mask = tl.full(
                    (), (0xFF00 if p == 0 else 0xFFFF), dtype=tl.uint32
                )

    write_pos = tl.full((), 0, dtype=tl.int32)
    tie_left = remaining
    pos = 0
    while pos < length:
        offs = pos + tl.arange(0, BLOCK)
        m = offs < length
        x = tl.load(row_base + start + offs, mask=m, other=-float("inf"))
        x_f32 = x.to(tl.bfloat16).to(tl.float32)
        x_f32 = tl.where(x_f32 == x_f32, x_f32, -float("inf"))
        bits = (x_f32.to(tl.uint32, bitcast=True) >> 16) & 0xFFFF
        sign_neg = (bits & 0x8000) != 0
        u = tl.where(sign_neg, (~bits) & 0xFFFF, bits ^ 0x8000)
        u_cmp = u & final_mask
        gt = m & (u_cmp > prefix)
        eq = m & (u_cmp == prefix)
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0)
        take_eq = eq & (eq_rank <= tie_left)
        take = gt | take_eq
        take_cnt = tl.sum(take.to(tl.int32), axis=0)
        if take_cnt > 0:
            slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(
                out_ptr + row * out_stride + slot,
                offs.to(tl.int32),
                mask=take & (slot < K),
            )
            write_pos += take_cnt
            tie_left -= tl.sum(take_eq.to(tl.int32), axis=0)
        pos += BLOCK


def qwen4_qsa_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    unordered: bool = False,
) -> torch.Tensor:
    """Select per-row block indices.

    The unordered accelerator path for k=512, contiguous rows and width
    >=4096 uses two BF16 radix passes, including for FP32 logits. Rounding
    can change which blocks are selected at the cutoff. Use ordered
    selection when the original score precision must be preserved.
    """
    rows, cols = logits.shape
    if (
        unordered
        and rows > 0
        and topk == 512
        and logits.stride(1) == 1
        and logits.device.type not in ("cpu", "meta")
    ):
        out = torch.empty(
            (rows, topk), dtype=torch.int32, device=logits.device
        )
        starts_i32 = row_starts.to(
            device=logits.device, dtype=torch.int32
        ).reshape(-1)
        ends_i32 = row_ends.to(
            device=logits.device, dtype=torch.int32
        ).reshape(-1)
        if cols >= 4096:
            _radix_topk_bf16_kernel[(rows,)](
                logits,
                starts_i32,
                ends_i32,
                out,
                logits.stride(0),
                out.stride(0),
                cols,
                K=512,
                BLOCK=1024 if rows >= 1024 else 2048,
                num_warps=4 if rows >= 1024 else 8,
            )
        else:
            _radix_topk_kernel[(rows,)](
                logits,
                starts_i32,
                ends_i32,
                out,
                logits.stride(0),
                out.stride(0),
                cols,
                K=512,
                BLOCK=1024,
                num_warps=8,
            )
        return out

    starts = row_starts.to(device=logits.device, dtype=torch.long).reshape(
        -1, 1
    )
    ends = row_ends.to(device=logits.device, dtype=torch.long).reshape(-1, 1)
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    k = min(topk, cols)
    if not rows or not k:
        return out
    columns = torch.arange(cols, device=logits.device).reshape(1, -1)
    masked = torch.where(
        (columns >= starts) & (columns < ends), logits, -float("inf")
    )
    indices = torch.topk(masked, k, dim=1).indices
    valid = (indices >= starts) & (indices < ends)
    out[:, :k] = torch.where(valid, indices - starts, -1).to(torch.int32)
    return out


__all__ = ["qwen4_qsa_topk"]

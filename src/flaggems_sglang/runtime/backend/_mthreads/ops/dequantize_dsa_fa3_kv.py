# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

__all__ = ["dequantize_dsa_fa3_kv"]


@triton.jit(do_not_specialize=["count", "capacity"])
def _dequantize(
    values,
    scales,
    indices,
    output,
    dense,
    active_count,
    count,
    capacity,
    packed_width: tl.constexpr,
    width: tl.constexpr,
    rows_per_program: tl.constexpr,
    write_dense: tl.constexpr,
    use_active_count: tl.constexpr,
    zero_invalid_slots: tl.constexpr,
):
    row = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)
    col = tl.arange(0, width)
    active = tl.load(active_count) if use_active_count else count
    live = (row < count) & (row < active)
    slot = tl.load(indices + row, live, other=-1).to(tl.int64)
    if zero_invalid_slots:
        valid = live & (slot >= 0) & (slot < capacity)
    else:
        slot = tl.maximum(slot, 0)
        valid = live & (slot < capacity)
    value = tl.load(
        values + slot[:, None] * packed_width + col[None, :],
        valid[:, None],
        other=0.0,
    ).to(tl.float32)
    scale = tl.load(
        scales + slot[:, None] * (packed_width // 4) + col[None, :] // 128,
        valid[:, None],
        other=0,
    )
    tl.store(
        output + row[:, None] * width + col[None, :],
        (value * scale).to(tl.bfloat16),
        live[:, None],
    )
    if write_dense:
        tl.store(dense + row, row, live)


def dequantize_dsa_fa3_kv(
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    dense_page_table: torch.Tensor | None = None,
    active_count: torch.Tensor | None = None,
    zero_invalid_slots: bool = False,
) -> torch.Tensor:
    """Gather packed NoPE FP8 rows and optionally emit dense page indices.

    Cache rows contain 256 or 512 E4M3 values followed by one FP32 scale per
    128 values. Negative indices select reserved slot zero unless
    zero_invalid_slots is set, in which case they are read as zero without
    accessing the cache. Out-of-range positive indices are always read as
    zero. Optional outputs are owned by
    the caller and have fixed shape for graph capture. When active_count is
    supplied, only the valid prefix of the slot plan is written.
    """
    if cache.ndim != 3 or cache.shape[1] != 1:
        raise ValueError(
            "Expected packed KV shaped [capacity, 1, packed_width]"
        )
    packed_width = cache.shape[-1]
    width = {264: 256, 528: 512}.get(packed_width)
    if (
        width is None
        or cache.dtype != torch.float8_e4m3fn
        or not cache.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
        or slots.device != cache.device
        or not slots.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous packed NoPE FP8 KV and integer slots"
        )
    count = slots.numel()
    shape = (count, 1, width)
    if output is None:
        output = torch.empty(shape, dtype=torch.bfloat16, device=cache.device)
    elif (
        output.shape != shape
        or output.dtype != torch.bfloat16
        or output.device != cache.device
        or not output.is_contiguous()
    ):
        raise ValueError("Invalid BF16 dequantization output")
    if dense_page_table is not None and (
        dense_page_table.shape != slots.shape
        or dense_page_table.dtype != slots.dtype
        or dense_page_table.device != slots.device
        or not dense_page_table.is_contiguous()
    ):
        raise ValueError("Invalid dense page table output")
    if active_count is not None and (
        active_count.shape != (1,)
        or active_count.dtype != torch.int32
        or active_count.device != slots.device
    ):
        raise ValueError("Expected a device int32 compact slot count")
    if count:
        with torch.get_device_module(cache.device).device(cache.device):
            rows = cache.view(-1, packed_width)
            _dequantize[(triton.cdiv(count, 4),)](
                rows[:, :width],
                rows[:, width:].view(torch.float32),
                slots,
                output,
                slots if dense_page_table is None else dense_page_table,
                slots if active_count is None else active_count,
                count,
                rows.shape[0],
                packed_width,
                width,
                4,
                dense_page_table is not None,
                active_count is not None,
                zero_invalid_slots,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return output

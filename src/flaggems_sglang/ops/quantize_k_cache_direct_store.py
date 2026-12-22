# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Initial Triton implementation from SGLang's NSA key cache."""

import torch
import triton
import triton.language as tl


def can_quantize_k_cache_direct_store(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
) -> bool:
    """Check the exact no-RoPE NSA FP8 cache layout used by the direct store."""
    if k_nope.ndim == 3:
        if k_nope.shape[1] != 1:
            return False
        k_nope = k_nope.squeeze(1)
    if k_rope.ndim == 3:
        if k_rope.shape[1] != 1:
            return False
        k_rope = k_rope.squeeze(1)
    return bool(
        kv_buffer.device.type not in ("cpu", "meta")
        and kv_buffer.device == k_nope.device == k_rope.device == loc.device
        and kv_buffer.dtype == torch.uint8
        and kv_buffer.ndim == 3
        and kv_buffer.shape[1] == 1
        and kv_buffer.shape[2] == 528
        and kv_buffer.stride(2) == 1
        and kv_buffer.storage_offset() % 4 == 0
        and all(stride % 4 == 0 for stride in kv_buffer.stride()[:-1])
        and k_nope.dtype == torch.bfloat16
        and k_nope.ndim == 2
        and k_nope.shape[1] == 512
        and k_nope.stride(1) == 1
        and k_rope.dtype == torch.bfloat16
        and k_rope.ndim == 2
        and k_rope.shape == (k_nope.shape[0], 0)
        and loc.dtype in (torch.int32, torch.int64)
        and loc.ndim == 1
        and loc.is_contiguous()
        and loc.numel() == k_nope.shape[0]
    )


def quantize_k_cache_direct_store(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
) -> None:
    """Quantize no-RoPE NSA K and write its final paged-cache bytes directly."""
    if not can_quantize_k_cache_direct_store(kv_buffer, loc, k_nope, k_rope):
        raise ValueError("unsupported NSA K-cache layout for direct FP8 store")
    if loc.numel() == 0:
        return
    k_nope_2d = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    if kv_buffer.device.type == "npu":
        _launch_ascend_baseline(kv_buffer, loc, k_nope_2d)
        return

    kv_buffer_fp8 = kv_buffer.view(torch.float8_e4m3fn)
    kv_buffer_scale = kv_buffer.view(torch.float32)
    _quantize_k_cache_direct_store_kernel[(loc.numel(), 4)](
        kv_buffer_fp8,
        kv_buffer_scale,
        k_nope_2d,
        loc,
        kv_buffer_fp8.stride(0),
        kv_buffer_scale.stride(0),
        k_nope_2d.stride(0),
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        GROUP_SIZE=128,
        num_warps=4,
    )


@triton.jit
def _quantize_k_cache_direct_store_kernel(
    kv_buffer_fp8_ptr,
    kv_buffer_scale_ptr,
    k_nope_ptr,
    loc_ptr,
    CACHE_ROW_STRIDE: tl.constexpr,
    SCALE_ROW_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Match ``_quantize_k_cache_fast_kernel`` and scatter its final bytes."""
    token_id = tl.program_id(0)
    group_id = tl.program_id(1)
    key_offsets = group_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    key_values = tl.load(
        k_nope_ptr + token_id * KEY_ROW_STRIDE + key_offsets
    ).to(tl.float32)

    # Keep the existing no-RoPE scale and conversion sequence exactly. In
    # particular, this path intentionally has no epsilon floor.
    scale = tl.max(tl.abs(key_values)) / FP8_MAX
    inverse_scale = 1.0 / scale
    quantized_values = tl.clamp(
        key_values * inverse_scale, FP8_MIN, FP8_MAX
    ).to(kv_buffer_fp8_ptr.dtype.element_ty)

    cache_slot = tl.load(loc_ptr + token_id).to(tl.int64)
    tl.store(
        kv_buffer_fp8_ptr + cache_slot * CACHE_ROW_STRIDE + key_offsets,
        quantized_values,
    )
    # The physical row is [512 FP8 bytes | 4 FP32 scales].
    tl.store(
        kv_buffer_scale_ptr + cache_slot * SCALE_ROW_STRIDE + 128 + group_id,
        scale,
    )


@triton.jit
def _encode_e4m3fn(v, M: tl.constexpr, BIAS: tl.constexpr, MAX: tl.constexpr):
    raw = v.to(tl.int32, bitcast=True)
    sign = raw >> 24 & 128
    mag = tl.minimum(
        raw & 2147483647,
        tl.full((), MAX, tl.float32).to(tl.int32, bitcast=True),
    )
    normal = (
        mag
        + tl.full((), (1 << 22 - M) - 1 - (127 - BIAS << 23), tl.int32)
        + (mag >> 23 - M & 1)
        >> 23 - M
    )
    magic = tl.full((), 2.0 ** (24 - BIAS - M), tl.float32)
    sub = (mag.to(tl.float32, bitcast=True) + magic).to(tl.int32, bitcast=True)
    code = tl.where(mag < 128 - BIAS << 23, sub, normal)
    return (code | sign).to(tl.uint8)


@triton.jit
def _quantize_k_cache_direct_store_ascend_kernel(
    cache_bytes,
    cache_scales,
    key_rows,
    cache_locations,
    CACHE_ROW_STRIDE: tl.constexpr,
    SCALE_ROW_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
):
    token_index = tl.program_id(0)
    group_index = tl.program_id(1)
    key_offsets = group_index * 128 + tl.arange(0, 128)
    key_values = tl.load(
        key_rows + token_index * KEY_ROW_STRIDE + key_offsets
    ).to(tl.float32)
    scale = tl.max(tl.abs(key_values)) / 448.0
    inverse_scale = 1.0 / scale
    normalized_values = tl.clamp(key_values * inverse_scale, -448.0, 448.0)
    quantized_bytes = _encode_e4m3fn(normalized_values, 3, 7, 448.0)
    cache_slot = tl.load(cache_locations + token_index).to(tl.int64)
    tl.store(
        cache_bytes + cache_slot * CACHE_ROW_STRIDE + key_offsets,
        quantized_bytes,
    )
    tl.store(
        cache_scales + cache_slot * SCALE_ROW_STRIDE + 128 + group_index, scale
    )


def _launch_ascend_baseline(kv_buffer, cache_locations, key_rows):
    cache_scales = kv_buffer.view(torch.float32)
    # The Ascend 910B runtime limits the product of grid dimensions to 65535.
    tokens_per_launch = 65535 // 4
    token_count = cache_locations.numel()
    for token_start in range(0, token_count, tokens_per_launch):
        token_end = min(token_start + tokens_per_launch, token_count)
        _quantize_k_cache_direct_store_ascend_kernel[
            (token_end - token_start, 4)
        ](
            kv_buffer,
            cache_scales,
            key_rows[token_start:token_end],
            cache_locations[token_start:token_end],
            kv_buffer.stride(0),
            cache_scales.stride(0),
            key_rows.stride(0),
            num_warps=4,
        )


__all__ = ["quantize_k_cache_direct_store"]

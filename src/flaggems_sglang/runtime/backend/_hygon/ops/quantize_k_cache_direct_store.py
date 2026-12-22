# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_sglang.ops.quantize_k_cache_direct_store import (
    _quantize_k_cache_direct_store_kernel,
    can_quantize_k_cache_direct_store,
)


@triton.jit
def _quantize_k_cache_rows(
    cache_values,
    cache_scales,
    key_rows,
    cache_locations,
    token_count,
    CACHE_ROW_STRIDE: tl.constexpr,
    SCALE_ROW_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
    HAS_TAIL: tl.constexpr = True,
    USE_TLE: tl.constexpr = False,
):
    token_indices = tl.program_id(0) * TOKENS_PER_PROGRAM + tl.arange(
        0, TOKENS_PER_PROGRAM
    )
    group_indices = tl.arange(0, 4)
    group_columns = tl.arange(0, 128)
    key_columns = group_indices[:, None] * 128 + group_columns[None, :]
    key_ptr = (
        key_rows
        + token_indices[:, None, None] * KEY_ROW_STRIDE
        + key_columns[None, :, :]
    )
    if HAS_TAIL:
        values = tl.load(
            key_ptr, token_indices[:, None, None] < token_count, other=0
        )
        if USE_TLE:
            loc_smem = tle.gpu.alloc(
                [TOKENS_PER_PROGRAM],
                cache_locations.dtype.element_ty,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            tle.gpu.copy(
                cache_locations + token_indices,
                loc_smem,
                [TOKENS_PER_PROGRAM],
                mask=token_indices < token_count,
            )
            tl.debug_barrier()
            cache_slots = tl.load(
                tle.gpu.local_ptr(
                    loc_smem, (tl.arange(0, TOKENS_PER_PROGRAM),)
                )
            )
        else:
            cache_slots = tl.load(
                cache_locations + token_indices,
                token_indices < token_count,
                other=0,
            )
    else:
        values = tl.load(key_ptr)
        if USE_TLE:
            loc_smem = tle.gpu.alloc(
                [TOKENS_PER_PROGRAM],
                cache_locations.dtype.element_ty,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            tle.gpu.copy(
                cache_locations + token_indices,
                loc_smem,
                [TOKENS_PER_PROGRAM],
            )
            tl.debug_barrier()
            cache_slots = tl.load(
                tle.gpu.local_ptr(
                    loc_smem, (tl.arange(0, TOKENS_PER_PROGRAM),)
                )
            )
        else:
            cache_slots = tl.load(cache_locations + token_indices)
    values = values.to(tl.float32)
    scale = tl.max(tl.abs(values), axis=2) / 448.0
    inverse = 1.0 / scale
    quantized = tl.clamp(values * inverse[:, :, None], -448.0, 448.0).to(
        cache_values.dtype.element_ty
    )

    cache_slots = cache_slots.to(tl.int32)
    cache_ptr = (
        cache_values
        + cache_slots[:, None, None] * CACHE_ROW_STRIDE
        + key_columns[None, :, :]
    )
    scale_ptr = (
        cache_scales
        + cache_slots[:, None] * SCALE_ROW_STRIDE
        + 128
        + group_indices[None, :]
    )
    if HAS_TAIL:
        tl.store(
            cache_ptr, quantized, token_indices[:, None, None] < token_count
        )
        tl.store(scale_ptr, scale, token_indices[:, None] < token_count)
    else:
        tl.store(cache_ptr, quantized)
        tl.store(scale_ptr, scale)


def quantize_k_cache_direct_store(kv_buffer, loc, k_nope, k_rope):
    if not can_quantize_k_cache_direct_store(kv_buffer, loc, k_nope, k_rope):
        raise ValueError("unsupported NSA K-cache layout for direct FP8 store")
    token_count = loc.numel()
    if token_count == 0:
        return

    version = os.environ.get("GET_FLAGGEMS_VERSION", "v2")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    key_rows = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    cache_fp8 = kv_buffer.view(torch.float8_e4m3fn)
    cache_scales = kv_buffer.view(torch.float32)
    use_four_rows = version in ("v1", "v2") and token_count >= 2048
    tokens_per_program = 4 if use_four_rows else 1

    # Locations are valid cache indices. Bound scalar offsets before using i32.
    max_cache_offset = (kv_buffer.shape[0] - 1) * cache_fp8.stride(0) + 527
    max_key_offset = (
        triton.cdiv(token_count, tokens_per_program) * tokens_per_program - 1
    ) * key_rows.stride(0) + 511
    if token_count < 32 or max(max_cache_offset, max_key_offset) >= 2**31:
        _quantize_k_cache_direct_store_kernel[(token_count, 4)](
            cache_fp8,
            cache_scales,
            key_rows,
            loc,
            cache_fp8.stride(0),
            cache_scales.stride(0),
            key_rows.stride(0),
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            GROUP_SIZE=128,
            num_warps=4,
        )
        return

    num_warps = (2 if version == "v2" else 4) if use_four_rows else 1
    _quantize_k_cache_rows[(triton.cdiv(token_count, tokens_per_program),)](
        cache_fp8,
        cache_scales,
        key_rows,
        loc,
        token_count,
        cache_fp8.stride(0),
        cache_scales.stride(0),
        key_rows.stride(0),
        tokens_per_program,
        token_count % tokens_per_program != 0,
        use_four_rows,
        num_warps=num_warps,
    )


__all__ = ["quantize_k_cache_direct_store"]

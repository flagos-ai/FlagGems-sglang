# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_sglang.ops.quantize_k_cache_direct_store import (
    can_quantize_k_cache_direct_store,
)
from flaggems_sglang.runtime.backend._ascend.ops.fp8_quantize import _encode


@triton.jit
def _quantize_store_token_groups(
    cache_values,
    cache_scales,
    key_rows,
    cache_locations,
    token_count,
    CACHE_ROW_STRIDE: tl.constexpr,
    SCALE_ROW_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    PERSISTENT: tl.constexpr,
    USE_TLE: tl.constexpr = False,
):
    first_token = tl.program_id(0).to(tl.int64)
    token_limit = token_count if PERSISTENT else first_token + 1
    group_indices = tl.arange(0, 4)
    column_offsets = group_indices[:, None] * 128 + tl.arange(0, 128)[None, :]
    for token_index in range(first_token, token_limit, tl.num_programs(0)):
        if USE_TLE:
            key_buf = tle.dsa.alloc(
                [4, 128], key_rows.dtype.element_ty, tle.dsa.ascend.UB
            )
            src_ptr = key_rows + token_index * KEY_ROW_STRIDE + column_offsets
            tle.dsa.copy(src_ptr, key_buf, [4, 128])
            values = tle.dsa.to_tensor(key_buf).to(tl.float32)
        else:
            src_ptr = key_rows + token_index * KEY_ROW_STRIDE + column_offsets
            values = tl.load(src_ptr).to(tl.float32)
        group_scales = tl.max(tl.abs(values), axis=1) / 448.0
        # Scalar per-group reciprocals match golden rounding bit-for-bit.
        scale_0 = tl.sum(tl.where(group_indices == 0, group_scales, 0.0), 0)
        scale_1 = tl.sum(tl.where(group_indices == 1, group_scales, 0.0), 0)
        scale_2 = tl.sum(tl.where(group_indices == 2, group_scales, 0.0), 0)
        scale_3 = tl.sum(tl.where(group_indices == 3, group_scales, 0.0), 0)
        inv_0 = 1.0 / scale_0
        inv_1 = 1.0 / scale_1
        inv_2 = 1.0 / scale_2
        inv_3 = 1.0 / scale_3
        inverse_scales = tl.where(
            group_indices == 0,
            inv_0,
            tl.where(
                group_indices == 1,
                inv_1,
                tl.where(group_indices == 2, inv_2, inv_3),
            ),
        )
        normalized = tl.clamp(values * inverse_scales[:, None], -448.0, 448.0)
        quantized = _encode(normalized, 3, 7, 448.0)
        cache_slot = tl.load(cache_locations + token_index).to(tl.int64)
        tl.store(
            cache_values + cache_slot * CACHE_ROW_STRIDE + column_offsets,
            quantized,
        )
        tl.store(
            cache_scales + cache_slot * SCALE_ROW_STRIDE + 128 + group_indices,
            group_scales,
        )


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
    cache_scales = kv_buffer.view(torch.float32)
    program_limit = 40
    token_programs = min(token_count, program_limit)
    use_tle = version in ("v1", "v2")
    options = (
        {"limit_auto_multi_buffer_only_for_local_buffer": True}
        if version == "v2"
        else {}
    )
    _quantize_store_token_groups[(token_programs,)](
        kv_buffer,
        cache_scales,
        key_rows,
        loc,
        token_count,
        kv_buffer.stride(0),
        cache_scales.stride(0),
        key_rows.stride(0),
        token_count > token_programs,
        use_tle,
        **options,
    )


__all__ = ["quantize_k_cache_direct_store"]

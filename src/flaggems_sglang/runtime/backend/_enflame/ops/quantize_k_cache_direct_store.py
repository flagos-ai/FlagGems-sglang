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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.quantize_k_cache_direct_store import (
    can_quantize_k_cache_direct_store,
)

_MAX_GRID_X = 65535


@triton.jit
def _quantize_k_cache_direct_store_kernel(
    kv_buffer_fp8_ptr,
    kv_buffer_scale_ptr,
    k_nope_ptr,
    loc_ptr,
    token_count,
    CACHE_ROW_STRIDE: tl.constexpr,
    SCALE_ROW_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    group_id = tl.program_id(1)
    key_offsets = group_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    num_progs = tl.num_programs(0)
    # grid.x is clamped to the hardware limit, so tokens stride over programs.
    for token_id in tl.range(tl.program_id(0), token_count, num_progs):
        key_values = tl.load(
            k_nope_ptr + token_id * KEY_ROW_STRIDE + key_offsets
        ).to(tl.float32)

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
        tl.store(
            kv_buffer_scale_ptr
            + cache_slot * SCALE_ROW_STRIDE
            + 128
            + group_id,
            scale,
        )


def quantize_k_cache_direct_store(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
) -> None:
    if not can_quantize_k_cache_direct_store(kv_buffer, loc, k_nope, k_rope):
        raise ValueError("unsupported NSA K-cache layout for direct FP8 store")
    token_count = loc.numel()
    if token_count == 0:
        return
    k_nope_2d = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    kv_buffer_fp8 = kv_buffer.view(torch.float8_e4m3fn)
    kv_buffer_scale = kv_buffer.view(torch.float32)

    grid = (min(token_count, _MAX_GRID_X), 4)
    _quantize_k_cache_direct_store_kernel[grid](
        kv_buffer_fp8,
        kv_buffer_scale,
        k_nope_2d,
        loc,
        token_count,
        kv_buffer_fp8.stride(0),
        kv_buffer_scale.stride(0),
        k_nope_2d.stride(0),
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        GROUP_SIZE=128,
        num_warps=4,
    )


__all__ = ["quantize_k_cache_direct_store"]

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused C8 KV quantization and store into physical Ascend cache slots."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["glm53_write_c8_kv_cache"]


@triton.jit
def _encode_int8(values, amax):
    inverse = 127.0 / tl.where(amax > 0.0, amax, 1.0)
    scaled = values * inverse[:, None]
    # The bias has FP32 spacing 1 and zero low mantissa bits. RNE addition
    # makes the low byte equal to the signed quantization code in [-127, 127].
    return (scaled + 12582912.0).to(tl.int32, bitcast=True).to(tl.int8)


@triton.jit
def _quantize_rows(values):
    amax = tl.max(tl.abs(values), axis=1)
    return _encode_int8(values, amax), amax * (1.0 / 127.0)


@triton.jit(do_not_specialize=["tokens"])
def _write_c8_blocks(
    latent,
    block_slots,
    cache,
    cache_f32,
    tokens,
    tile_rows: tl.constexpr,
):
    block = tl.program_id(0)
    first = block * tile_rows
    base = tl.load(block_slots + block).to(tl.int64)
    if base >= 0:
        group_rows = tl.arange(0, tile_rows * 4)
        row = group_rows // 4
        group = group_rows % 4
        channel = tl.arange(0, 128)
        token = first + row
        valid = token < tokens
        slot = base + row
        values = tl.load(
            latent
            + token[:, None] * 512
            + group[:, None] * 128
            + channel[None, :],
            valid[:, None],
            0,
        ).to(tl.float32)
        quant, scale = _quantize_rows(values)
        tl.store(
            cache
            + slot[:, None] * 656
            + group[:, None] * 128
            + channel[None, :],
            quant,
            valid[:, None],
        )
        tl.store(cache_f32 + slot * 164 + 160 + group, scale, valid)
        rope_rows = tl.arange(0, tile_rows)
        rope_slots = base + rope_rows
        tl.store(
            cache + rope_slots[:, None] * 656 + 512 + channel[None, :],
            0,
            (first + rope_rows < tokens)[:, None],
        )


def glm53_write_c8_kv_cache(
    latent: torch.Tensor,
    block_slots: torch.Tensor,
    cache: torch.Tensor,
    *,
    row_tile: int = 8,
) -> None:
    """Write 656-byte C8 records for blocks of consecutive physical slots.

    For input rows [i*row_tile : (i+1)*row_tile], block_slots[i] gives the
    first destination slot. Blocks can be in any order and must be disjoint
    and in bounds. A negative start skips the whole block. Slot zero is valid.
    Each record contains 512 INT8 values, 128 zero bytes and four FP32 scales.
    """
    if (
        latent.ndim != 2
        or latent.shape[1] != 512
        or latent.dtype != torch.bfloat16
        or latent.device.type != "npu"
        or not latent.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous [T, 512] BF16 latent rows on Ascend"
        )
    if row_tile not in (4, 8):
        raise ValueError("expected a C8 tile of 4 or 8 rows")
    tokens = latent.shape[0]
    blocks = triton.cdiv(tokens, row_tile)
    if (
        block_slots.shape != (blocks,)
        or not block_slots.is_contiguous()
        or block_slots.dtype not in (torch.int32, torch.int64)
        or block_slots.device != latent.device
    ):
        raise ValueError(
            "expected one contiguous integer slot per input block"
        )
    if (
        cache.ndim != 2
        or cache.shape[1] != 656
        or cache.dtype != torch.int8
        or cache.device != latent.device
        or not cache.is_contiguous()
        or cache.storage_offset() % 4
    ):
        raise ValueError(
            "expected an aligned contiguous [slots, 656] INT8 cache"
        )
    if tokens:
        with torch.npu.device(latent.device):
            _write_c8_blocks[(blocks,)](
                latent,
                block_slots,
                cache,
                cache.view(torch.float32),
                tokens,
                row_tile,
                enable_fp_fusion=False,
            )

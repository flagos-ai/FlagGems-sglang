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

"""Gather paged GLM-5.3 prefill history into BF16 on HCU."""

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None


@triton.jit(do_not_specialize=["rows"])
def _upconvert_kv_tile(
    FP8,
    Scales,
    Physical,
    Out,
    rows,
    TILE_ROWS: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    COLUMN_LAYOUT: tl.constexpr,
):
    local_row = tle.gpu.set_layout(tl.arange(0, TILE_ROWS), ROW_LAYOUT)
    channel = tle.gpu.set_layout(tl.arange(0, 512), COLUMN_LAYOUT)
    slot = tl.program_id(0) * TILE_ROWS + local_row
    valid = slot < rows
    physical = tl.load(Physical + slot, valid, other=0).to(tl.int64)
    value = tl.load(
        FP8 + physical[:, None] * 528 + channel[None, :],
        valid[:, None],
        other=0,
    ).to(tl.float32)
    scale = tl.load(
        Scales + physical[:, None] * 132 + 128 + channel[None, :] // 128,
        valid[:, None],
        other=0,
    )
    # BF16 destinations exceed the signed 32-bit element-offset range once
    # packed requests materialize more than 2**22 KV rows (4 GiB).
    output_row = slot.to(tl.int64)
    tl.store(
        Out + output_row[:, None] * 512 + channel[None, :],
        value * scale,
        valid[:, None],
    )


def _launch_kv_tile(fp8, scales, physical, output, *, tile_rows):
    """Materialize valid destinations, with one wave assigned to two rows."""
    layout = tle.gpu.BlockEncoding([1, 4], [2, 32], [4, 1], [1, 0])
    rows = physical.numel()
    _upconvert_kv_tile[(triton.cdiv(rows, tile_rows),)](
        fp8,
        scales,
        physical,
        output,
        rows,
        tile_rows,
        tle.gpu.SlicedEncoding(1, layout),
        tle.gpu.SlicedEncoding(0, layout),
        num_warps=4,
    )


@triton.jit(do_not_specialize=["rows"])
def _dequantize_glm53_history(FP8, Scale, Physical, Out, rows):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    column = tl.arange(0, 512)
    valid = row < rows
    slot = tl.load(Physical + row, valid, other=0).to(tl.int64)
    quant = tl.load(
        FP8 + 528 * slot[:, None] + column[None, :], valid[:, None], other=0
    ).to(tl.float32)
    scale = tl.load(
        Scale + 132 * slot[:, None] + 128 + column[None, :] // 128,
        valid[:, None],
        other=0,
    )
    # A packed prefill batch can produce more than 4 GiB of BF16 rows.
    output_row = row.to(tl.int64)
    tl.store(
        Out + 512 * output_row[:, None] + column[None, :],
        quant * scale,
        valid[:, None],
    )


def glm53_dequantize_prefill_kv(
    packed: torch.Tensor,
    physical: torch.Tensor,
    *,
    tile_rows: int = 4,
) -> torch.Tensor:
    """Gather valid physical slots from 528-byte FP8 no-RoPE KV rows.

    Each record holds 512 E4M3FN values and four FP32 scales. Slots index
    flattened records and may repeat. The contiguous BF16 result has shape
    [len(physical), 1, 512]. Tiles wider than four rows use TLE when available.
    """
    if (
        not packed.is_cuda
        or packed.dtype != torch.float8_e4m3fn
        or packed.ndim not in (3, 4)
        or packed.shape[-2:] != (1, 528)
        or not packed.is_contiguous()
        or packed.storage_offset() % 4
        or physical.device != packed.device
        or physical.dtype != torch.int32
        or physical.ndim != 1
        or not physical.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous GLM FP8 KV rows and int32 physical slots"
        )
    rows = physical.numel()
    out = torch.empty(
        (rows, 1, 512), device=packed.device, dtype=torch.bfloat16
    )
    if tile_rows not in (4, 8, 16):
        raise ValueError("Expected a 4-, 8- or 16-row GLM prefill KV tile")
    if rows and tile_rows != 4 and tle is not None:
        _launch_kv_tile(
            packed,
            packed.view(torch.float32),
            physical,
            out,
            tile_rows=tile_rows,
        )
    elif rows:
        _dequantize_glm53_history[(triton.cdiv(rows, 4),)](
            packed,
            packed.view(torch.float32),
            physical,
            out,
            rows,
            num_warps=2,
        )
    return out


__all__ = ["glm53_dequantize_prefill_kv"]

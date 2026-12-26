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

"""MUSA kernels for the guarded Unlimited-OCR F2 dispatch signatures."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


__all__ = ["ocr_visual_outer_add", "ocr_clip_bicubic", "ocr_prefill_argmax"]


@triton.jit
def _bicubic_horizontal(src, weights, horizontal, CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = p < CHANNELS * 16 * 10
    row, x = p // 10, p % 10
    result = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(16):
        weight = tl.load(weights + x * 16 + tap)
        value = tl.load(src + row * 16 + tap, valid & (weight != 0), 0)
        result += value * weight
    tl.store(horizontal + p, result, valid)


@triton.jit
def _bicubic_vertical(horizontal, weights, out, CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = p < CHANNELS * 10 * 10
    channel, y, x = p // 100, p // 10 % 10, p % 10
    result = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(16):
        weight = tl.load(weights + y * 16 + tap)
        value = tl.load(horizontal + channel * 160 + tap * 10 + x, valid & (weight != 0), 0)
        result += value * weight
    tl.store(out + p, result, valid)


def _cubic_filter(distance):
    x = abs(distance)
    if x < 1:
        return ((1.5 * x - 2.5) * x) * x + 1
    if x < 2:
        return ((-0.5 * x + 2.5) * x - 4) * x + 2
    return 0.0


@lru_cache(maxsize=8)
def _resize_weights(device):
    scale = 16 / 10
    weights = []
    for out in range(10):
        center = (out + 0.5) * scale - 0.5
        row = [_cubic_filter((sample - center) / scale) for sample in range(16)]
        weight_sum = sum(row)
        weights.append([weight / weight_sum for weight in row])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def ocr_clip_bicubic(tensor, output_size, align_corners, scales_h=None, scales_w=None):
    channels = tensor.shape[1]
    horizontal = torch.empty((channels, 16, 10), dtype=tensor.dtype, device=tensor.device)
    output = torch.empty((1, channels, 10, 10), dtype=tensor.dtype, device=tensor.device)
    with torch.musa.device(tensor.device):
        weights = _resize_weights(tensor.device)
        _bicubic_horizontal[(triton.cdiv(horizontal.numel(), 128),)](
            tensor, weights, horizontal, channels, 128,
        )
        _bicubic_vertical[(triton.cdiv(output.numel(), 128),)](
            horizontal, weights, output, channels, 128,
        )
    return output


@triton.jit
def _f2_argmax_tiles(src, values, indexes, COLS: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    valid = cols < COLS
    x = tl.load(src + row * COLS + cols, valid, -float("inf"))
    nan = valid & (x != x)
    first_nan = tl.min(tl.where(nan, cols, COLS), 0)
    largest = tl.max(tl.where(nan, -float("inf"), x), 0)
    first = tl.min(tl.where(valid & (x == largest), cols, COLS), 0)
    tl.store(values + row * TILES + tile, tl.where(first_nan < COLS, float("nan"), largest))
    tl.store(indexes + row * TILES + tile, tl.where(first_nan < COLS, first_nan, first))


@triton.jit
def _f2_argmax_merge(values, indexes, out, COLS: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    valid = tile < TILES
    x = tl.load(values + row * TILES + tile, valid, -float("inf"))
    idx = tl.load(indexes + row * TILES + tile, valid, COLS)
    nan = valid & (x != x)
    first_nan = tl.min(tl.where(nan, idx, COLS), 0)
    largest = tl.max(tl.where(nan, -float("inf"), x), 0)
    first = tl.min(tl.where(valid & (x == largest), idx, COLS), 0)
    tl.store(out + row, tl.where(first_nan < COLS, first_nan, first).to(tl.int64))


def ocr_prefill_argmax(tensor, dim=None, keepdim=False):
    rows, cols = tensor.shape
    tiles = triton.cdiv(cols, 1024)
    values = torch.empty((rows, tiles), dtype=tensor.dtype, device=tensor.device)
    indexes = torch.empty((rows, tiles), dtype=torch.int32, device=tensor.device)
    out = torch.empty((rows,), dtype=torch.long, device=tensor.device)
    with torch.musa.device(tensor.device):
        _f2_argmax_tiles[(tiles, rows)](tensor, values, indexes, cols, tiles, 1024)
        _f2_argmax_merge[(rows,)](values, indexes, out, cols, tiles, triton.next_power_of_2(tiles))
    return out


@triton.jit
def _outer_add(left, right, output, elements, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // (HEIGHT * WIDTH)
    h = (offsets // WIDTH) % HEIGHT
    w = offsets % WIDTH
    valid = offsets < elements
    x = tl.load(left + rows * HEIGHT + h, valid, 0).to(tl.float32)
    y = tl.load(right + rows * WIDTH + w, valid, 0).to(tl.float32)
    tl.store(output + offsets, x + y, valid)


def ocr_visual_outer_add(left, right, *, alpha=1):
    height, width = left.size(3), right.size(4)
    with torch.musa.device(left.device):
        out = torch.empty((*left.shape[:3], height, width), dtype=left.dtype, device=left.device)
        elements = out.numel()
        _outer_add[(triton.cdiv(elements, 1024),)](
            left, right, out, elements, height, width, 1024, num_warps=4,
        )
    return out

# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import torch
import triton
import triton.language as tl


@triton.jit
def _direct_3d_kernel(
    g,
    output,
    scale,
    SEQUENCE: tl.constexpr,
    HEADS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    head_block = tl.program_id(0)
    chunk = tl.program_id(1)
    batch = tl.program_id(2)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
    times = tl.arange(0, CHUNK_SIZE)[:, None]
    if REVERSE:
        times = CHUNK_SIZE - 1 - times
    offsets = (batch * SEQUENCE + chunk * CHUNK_SIZE + times) * HEADS + heads
    mask = heads < HEADS
    values = tl.load(g + offsets, mask=mask, other=0.0).to(tl.float32)
    values = tl.cumsum(values, axis=0)
    if HAS_SCALE:
        values *= scale
    tl.store(output + offsets, values, mask=mask)


@triton.jit
def _suffix_3d_kernel(
    g,
    output,
    scale,
    SEQUENCE: tl.constexpr,
    HEADS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """Reverse cumsum via the suffix-sum identity, no reversed scan.

    A reverse cumsum over a chunk is the suffix sum:
        suffix[i] = total - prefix[i] + x[i]
    where `prefix` is the ordinary forward cumsum and `total` its last element.
    Both are computed with forward scans only: the reversed `times` ramp made
    the hardware scan walk memory backwards, which measured 3-4x slower than
    the forward direction on 910B4 (112.7 us vs 7.2 us on the 32x256x64
    bfloat16 shape).  The identity is exact for fp32 accumulation over chunk
    lengths <= 128.
    """
    head_block = tl.program_id(0)
    chunk = tl.program_id(1)
    batch = tl.program_id(2)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
    times = tl.arange(0, CHUNK_SIZE)[:, None]
    offsets = (batch * SEQUENCE + chunk * CHUNK_SIZE + times) * HEADS + heads
    mask = heads < HEADS
    values = tl.load(g + offsets, mask=mask, other=0.0).to(tl.float32)
    prefix = tl.cumsum(values, axis=0)
    total = tl.sum(values, axis=0)
    values = total - prefix + values
    if HAS_SCALE:
        values *= scale
    tl.store(output + offsets, values, mask=mask)


def launch(g, chunk_size, reverse, scale, block_h, warps, transpose=False):
    batch, sequence, heads = g.shape
    output = torch.empty(g.shape, device=g.device, dtype=torch.float32)
    grid = (triton.cdiv(heads, block_h), sequence // chunk_size, batch)
    if reverse and not transpose:
        kernel = _suffix_3d_kernel
        args = (g, output, 1.0 if scale is None else scale)
        kw = {
            "SEQUENCE": sequence,
            "HEADS": heads,
            "CHUNK_SIZE": chunk_size,
            "BLOCK_H": block_h,
            "HAS_SCALE": scale is not None,
        }
    else:
        kernel = _direct_3d_kernel
        args = (g, output, 1.0 if scale is None else scale)
        kw = {
            "SEQUENCE": sequence,
            "HEADS": heads,
            "CHUNK_SIZE": chunk_size,
            "BLOCK_H": block_h,
            "REVERSE": reverse,
            "HAS_SCALE": scale is not None,
        }
    kernel[grid](*args, **kw, num_warps=warps)
    return output


def chunk_local_cumsum_scalar(g, chunk_size, reverse=False, scale=None):
    # block_h picks per (chunk_size, heads) from a 910B4 sweep over
    # {16, 32, 64, 128} x {2, 4, 8}; see benchmark/test_chunk_local_cumsum_scalar.
    _, sequence, heads = g.shape
    if chunk_size == 16:
        block_h, warps = (16, 4)
    elif chunk_size == 32:
        block_h, warps = (32, 4)
    elif chunk_size == 64:
        block_h, warps = (64, 8)
    elif chunk_size == 128:
        block_h, warps = (32, 4)
    else:
        block_h, warps = (32, 8)
    return launch(g, chunk_size, reverse, scale, block_h, warps)


__all__ = ["chunk_local_cumsum_scalar"]

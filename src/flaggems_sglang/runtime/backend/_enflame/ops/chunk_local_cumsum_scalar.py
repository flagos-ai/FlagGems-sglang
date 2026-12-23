# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""chunk_local_cumsum_scalar - local (per-chunk) cumulative sum along time."""

import torch
import triton
import triton.language as tl

_NUM_SP = 48
_MAX_TILE_ELEMS = 4096


@triton.jit
def _scan_persistent(
    g,
    out,
    scale,
    T: tl.constexpr,
    H: tl.constexpr,
    CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    TOTAL_CHUNKS: tl.constexpr,
    GRID_CHUNKS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    FORWARD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    NOMASK: tl.constexpr,
    USE_DOT: tl.constexpr,
    FLAT: tl.constexpr,
):
    program_chunk = tl.program_id(0)
    if USE_DOT:
        row = tl.arange(0, CHUNK)[:, None]
        col = tl.arange(0, CHUNK)[None, :]
        if FLAT:
            if FORWARD:
                tri = tl.where(row >= col, 1.0, 0.0).to(g.dtype.element_ty)
            else:
                tri = tl.where(row <= col, 1.0, 0.0).to(g.dtype.element_ty)
            flat = tl.arange(0, CHUNK * BLOCK_H)
            for batch_chunk in range(program_chunk, TOTAL_CHUNKS, GRID_CHUNKS):
                batch = batch_chunk // NUM_CHUNKS
                chunk = batch_chunk - batch * NUM_CHUNKS
                base = (batch * T + chunk * CHUNK) * H
                values = tl.reshape(tl.load(g + base + flat), (CHUNK, BLOCK_H))
                y = tl.dot(tri, values, out_dtype=tl.float32, allow_tf32=False)
                if HAS_SCALE:
                    y = y * scale
                tl.store(out + base + flat, tl.reshape(y, (CHUNK * BLOCK_H,)))
        else:
            head_block = tl.program_id(1)
            heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
            times = tl.arange(0, CHUNK)[:, None]
            rev_times = CHUNK - 1 - times
            if FORWARD:
                tri = tl.where(row <= col, 1.0, 0.0).to(g.dtype.element_ty)
            else:
                tri = tl.where(row >= col, 1.0, 0.0).to(g.dtype.element_ty)
            if not NOMASK:
                mask = heads < H
            for batch_chunk in range(program_chunk, TOTAL_CHUNKS, GRID_CHUNKS):
                batch = batch_chunk // NUM_CHUNKS
                chunk = batch_chunk - batch * NUM_CHUNKS
                offsets = (batch * T + chunk * CHUNK + rev_times) * H + heads
                if NOMASK:
                    values = tl.load(g + offsets)
                else:
                    values = tl.load(g + offsets, mask=mask, other=0.0)
                y = tl.dot(tri, values, out_dtype=tl.float32, allow_tf32=False)
                if HAS_SCALE:
                    y = y * scale
                if NOMASK:
                    tl.store(out + offsets, y)
                else:
                    tl.store(out + offsets, y, mask=mask)
    else:
        head_block = tl.program_id(1)
        heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
        times = tl.arange(0, CHUNK)[:, None]
        rev_times = CHUNK - 1 - times
        if not NOMASK:
            mask = heads < H
        for batch_chunk in range(program_chunk, TOTAL_CHUNKS, GRID_CHUNKS):
            batch = batch_chunk // NUM_CHUNKS
            chunk = batch_chunk - batch * NUM_CHUNKS
            offsets = (batch * T + chunk * CHUNK + rev_times) * H + heads
            if NOMASK:
                values = tl.load(g + offsets).to(tl.float32)
            else:
                values = tl.load(g + offsets, mask=mask, other=0.0).to(
                    tl.float32
                )
            s = tl.cumsum(values, axis=0)
            if FORWARD:
                z = tl.sum(values, axis=0)
                y = z[None, :] - s + values
            else:
                y = s
            if HAS_SCALE:
                y = y * scale
            if NOMASK:
                tl.store(out + offsets, y)
            else:
                tl.store(out + offsets, y, mask=mask)


def chunk_local_cumsum_scalar(g, chunk_size, reverse=False, scale=None):
    batch, time, heads = g.shape
    num_chunks = time // chunk_size
    total_chunks = batch * num_chunks
    grid_chunks = total_chunks if total_chunks < _NUM_SP else _NUM_SP

    use_dot = chunk_size >= 16 and (chunk_size & (chunk_size - 1)) == 0
    if use_dot:
        block_h = max(16, triton.next_power_of_2(heads))
    else:
        block_h = triton.next_power_of_2(heads)
    tile_cap = max(16, _MAX_TILE_ELEMS // chunk_size)
    while block_h > 16 and block_h > tile_cap:
        block_h //= 2
    num_col_blocks = triton.cdiv(heads, block_h)
    flat = use_dot and block_h == heads and num_col_blocks == 1

    out = torch.empty_like(g, dtype=torch.float32)
    grid = (
        (grid_chunks,)
        if num_col_blocks == 1
        else (grid_chunks, num_col_blocks)
    )
    _scan_persistent[grid](
        g,
        out,
        1.0 if scale is None else scale,
        T=time,
        H=heads,
        CHUNK=chunk_size,
        NUM_CHUNKS=num_chunks,
        TOTAL_CHUNKS=total_chunks,
        GRID_CHUNKS=grid_chunks,
        BLOCK_H=block_h,
        FORWARD=not reverse,
        HAS_SCALE=scale is not None,
        NOMASK=block_h == heads,
        USE_DOT=use_dot,
        FLAT=flat,
        num_warps=1,
        num_stages=1,
    )
    return out


__all__ = ["chunk_local_cumsum_scalar"]

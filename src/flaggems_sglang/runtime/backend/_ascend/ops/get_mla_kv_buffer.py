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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Ascend candidate for kvcache/get_mla_kv_buffer.

Gathered rows are copied into freshly allocated NoPE/RoPE outputs.

Kernel shape
  One program owns a tile of ``ROWS`` gathered rows and issues exactly two
  loads (the whole NoPE half and the whole RoPE half) plus two stores, so
  each cache line of a gathered row is touched once. The generic kernel
  keeps ``ROWS`` at 2-4 to stay within the launch-budget of other vendors;
  on the NPU a CTA of that size spends its whole budget on dispatch, and
  throughput scales linearly with the tile height until the UB limit.
  ``ROWS`` is picked from the row count so every size lands near the
  bandwidth sweet spot (32 rows for the launch-bound sizes, 64/128 for the
  larger ones).

  For row counts that would launch more CTAs than the NPU schedules well,
  the tile count is capped at ``_MAX_PROGRAMS`` and each program walks a
  strided sequence of tiles instead; this measures as fast as (or faster
  than) an oversized grid on the 4096-16384 row cases.

  The tile height is also capped by the unified-buffer budget: a row is
  widened to the next power of two, so a NoPE width just above 512 (576,
  as used by some MLA variants) becomes a 1024-lane block and the table's
  128-row tile would need 278 KB of a 192 KB UB.  Rows are halved until
  ``ROWS * (BLOCK_N + BLOCK_R)`` fits; the benchmark widths that already
  fit keep their measured row counts unchanged.

Row indices are widened to int64 before scaling by ``stride_kv``: the
address of a row in a 65536-slot cache exceeds 2^31 elements as soon as
the row is wider than 32K elements, so int32 arithmetic would wrap.
"""

import torch
import triton
import triton.language as tl

# Rows per program, indexed by the row count's bit_length. Sized so the
# launch-bound cases use a wide tile and the bandwidth-bound cases stay at
# the measured optimum (measured on 910B4: 32 rows up to ~1K rows, 64-128
# rows beyond that).
_ROWS_BY_LOG2 = (32, 32, 32, 32, 32, 32, 32, 64, 96, 128, 128)
# Tiles at or below this count launch one program per tile; above it the
# tile space is walked by a fixed-size grid.
_MAX_PROGRAMS = 40
# Lanes per program the unified buffer holds for one live tile: 192 KB of
# UB over the 2 bytes of a bf16/fp16 element. The table above was measured
# inside this budget at the benchmark widths; wider rows (whose pow2 block
# is larger) must shrink the row tile, and rows wider than the whole budget
# are walked in column chunks.
_UB_LANES = 96 * 1024
_MAX_CHUNK_LANES = 16 * 1024


@triton.jit(do_not_specialize=("n_rows",))
def _gather_split_kernel(
    kv_ptr,
    loc_ptr,
    nope_ptr,
    rope_ptr,
    n_rows,
    stride_kv,
    stride_loc,
    stride_n,
    stride_r,
    NOPE_D: tl.constexpr,
    ROPE_D: tl.constexpr,
    COL_N: tl.constexpr,
    NCHUNKS: tl.constexpr,
    COL_R: tl.constexpr,
    RCHUNKS: tl.constexpr,
    ROWS: tl.constexpr,
    TILES: tl.constexpr,
    PROGRAMS: tl.constexpr,
):
    d_n = tl.arange(0, COL_N)
    d_r = tl.arange(0, COL_R)
    # A single-chunk width is launched unmasked, exactly as before; the
    # masks below fold away for every shape the benchmark covers.
    full_n = NCHUNKS * COL_N == NOPE_D
    full_r = RCHUNKS * COL_R == ROPE_D

    for tile in range(tl.program_id(0), TILES, PROGRAMS):
        rows = tile * ROWS + tl.arange(0, ROWS)
        row_mask = rows < n_rows
        src = tl.load(loc_ptr + rows * stride_loc, mask=row_mask, other=0).to(
            tl.int64
        )
        src_ptr = kv_ptr + src[:, None] * stride_kv
        dst_n = nope_ptr + rows[:, None] * stride_n
        dst_r = rope_ptr + rows[:, None] * stride_r

        if full_n:
            vn = tl.load(
                src_ptr + d_n[None, :], mask=row_mask[:, None], other=0
            )
            tl.store(
                dst_n + d_n[None, :],
                vn.to(nope_ptr.dtype.element_ty),
                mask=row_mask[:, None],
            )
        else:
            for chunk in tl.static_range(NCHUNKS):
                off = chunk * COL_N + d_n
                keep = off < NOPE_D
                cn = tl.load(
                    src_ptr + off[None, :],
                    mask=row_mask[:, None] & keep[None, :],
                    other=0,
                )
                tl.store(
                    dst_n + off[None, :],
                    cn.to(nope_ptr.dtype.element_ty),
                    mask=row_mask[:, None] & keep[None, :],
                )
        if full_r:
            vr = tl.load(
                src_ptr + NOPE_D + d_r[None, :],
                mask=row_mask[:, None],
                other=0,
            )
            tl.store(
                dst_r + d_r[None, :],
                vr.to(rope_ptr.dtype.element_ty),
                mask=row_mask[:, None],
            )
        else:
            for chunk in tl.static_range(RCHUNKS):
                col = chunk * COL_R + d_r
                keep = col < ROPE_D
                cr = tl.load(
                    src_ptr + NOPE_D + col[None, :],
                    mask=row_mask[:, None] & keep[None, :],
                    other=0,
                )
                tl.store(
                    dst_r + col[None, :],
                    cr.to(rope_ptr.dtype.element_ty),
                    mask=row_mask[:, None] & keep[None, :],
                )


def _rows_for(n_loc):
    return _ROWS_BY_LOG2[min(n_loc.bit_length(), len(_ROWS_BY_LOG2) - 1)]


def _layout(dim):
    """Return ``(chunk, chunks)`` covering ``dim`` columns inside UB.

    A single chunk at the next power of two is the hot path; a dim whose
    pow2 block busts the chunk budget is walked in equal chunks.
    """
    if dim <= _MAX_CHUNK_LANES:
        return triton.next_power_of_2(max(dim, 1)), 1
    chunk = triton.next_power_of_2(triton.cdiv(dim, 4))
    return chunk, triton.cdiv(dim, chunk)


def get_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope):
    nope_dim = cache_k_nope.shape[-1]
    rope_dim = cache_k_rope.shape[-1]
    n_loc = loc.shape[0]

    nope = torch.empty_like(cache_k_nope)
    rope = torch.empty_like(cache_k_rope)
    if n_loc == 0:
        return nope, rope

    rows = _rows_for(n_loc)
    col_n, nchunks = _layout(nope_dim)
    col_r, rchunks = _layout(rope_dim)
    # Rows halve until one live tile fits the UB budget; the table's row
    # counts already fit at the benchmark widths (<= 512 + 64 lanes), so
    # they pass through untouched.
    while rows > 1 and rows * (col_n + col_r) > _UB_LANES:
        rows //= 2
    tiles = triton.cdiv(n_loc, rows)
    programs = min(_MAX_PROGRAMS, tiles)

    _gather_split_kernel[(programs,)](
        kv_buffer,
        loc,
        nope,
        rope,
        n_loc,
        kv_buffer.stride(0),
        loc.stride(0),
        nope.stride(0),
        rope.stride(0),
        NOPE_D=nope_dim,
        ROPE_D=rope_dim,
        COL_N=col_n,
        NCHUNKS=nchunks,
        COL_R=col_r,
        RCHUNKS=rchunks,
        ROWS=rows,
        TILES=tiles,
        PROGRAMS=programs,
        num_warps=1,
        num_stages=1,
    )
    return nope, rope


__all__ = ["get_mla_kv_buffer"]

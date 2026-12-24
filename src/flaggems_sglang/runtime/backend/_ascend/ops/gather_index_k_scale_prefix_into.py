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

"""Ascend implementations of the index K pool prefix gather."""

import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


def _get_version():
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


@triton.jit
def _copy_page_tile(
    buf,
    scale_buffer,
    page_indices,
    k_out,
    scale_out,
    seq_len,
    tile_id,
    SLOTS_PER_PAGE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    TILE_TOKENS: tl.constexpr,
    WORDS_PER_TOKEN: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    FULL_TILES: tl.constexpr,
    USE_TLE: tl.constexpr = False,
):
    page_id = tile_id // TILES_PER_PAGE
    physical_page = tl.load(page_indices + page_id).to(tl.int64)
    slot_start = (tile_id % TILES_PER_PAGE) * TILE_TOKENS
    token_start = page_id * SLOTS_PER_PAGE + slot_start
    slot_offsets = tl.arange(0, TILE_TOKENS)
    element_offsets = tl.arange(0, TILE_TOKENS * WORDS_PER_TOKEN)
    k_offset = (
        physical_page * (PAGE_BYTES * WORDS_PER_TOKEN // 128)
    ) + slot_start * WORDS_PER_TOKEN
    scale_offset = (
        physical_page * (PAGE_BYTES // 4) + SLOTS_PER_PAGE * 32 + slot_start
    )
    # A complete tile can omit all per-element tail predicates.
    if FULL_TILES:
        if USE_TLE:
            key_buf = tle.dsa.alloc(
                [TILE_TOKENS * WORDS_PER_TOKEN],
                buf.dtype.element_ty,
                tle.dsa.ascend.UB,
            )
            scale_buf = tle.dsa.alloc(
                [TILE_TOKENS],
                scale_buffer.dtype.element_ty,
                tle.dsa.ascend.UB,
            )
            tle.dsa.copy(
                buf + k_offset + element_offsets,
                key_buf,
                [TILE_TOKENS * WORDS_PER_TOKEN],
            )
            tle.dsa.copy(
                scale_buffer + scale_offset + slot_offsets,
                scale_buf,
                [TILE_TOKENS],
            )
            key_values = tle.dsa.to_tensor(key_buf)
            scale = tle.dsa.to_tensor(scale_buf)
        else:
            key_values = tl.load(buf + k_offset + element_offsets)
            scale = tl.load(scale_buffer + scale_offset + slot_offsets)
        tl.store(
            k_out + token_start * WORDS_PER_TOKEN + element_offsets, key_values
        )
        tl.store(scale_out + token_start + slot_offsets, scale)
    else:
        valid_tokens = tl.minimum(
            SLOTS_PER_PAGE - slot_start, seq_len - token_start
        )
        if USE_TLE:
            key_buf = tle.dsa.alloc(
                [TILE_TOKENS * WORDS_PER_TOKEN],
                buf.dtype.element_ty,
                tle.dsa.ascend.UB,
            )
            scale_buf = tle.dsa.alloc(
                [TILE_TOKENS],
                scale_buffer.dtype.element_ty,
                tle.dsa.ascend.UB,
            )
            if valid_tokens > 0:
                tle.dsa.copy(
                    buf + k_offset + element_offsets,
                    key_buf,
                    [valid_tokens * WORDS_PER_TOKEN],
                )
                tle.dsa.copy(
                    scale_buffer + scale_offset + slot_offsets,
                    scale_buf,
                    [valid_tokens],
                )
            key_values = tle.dsa.to_tensor(key_buf)
            scale = tle.dsa.to_tensor(scale_buf)
        else:
            key_values = tl.load(
                buf + k_offset + element_offsets,
                element_offsets < valid_tokens * WORDS_PER_TOKEN,
            )
            scale = tl.load(
                scale_buffer + scale_offset + slot_offsets,
                slot_offsets < valid_tokens,
            )
        tl.store(
            k_out + token_start * WORDS_PER_TOKEN + element_offsets,
            key_values,
            element_offsets < valid_tokens * WORDS_PER_TOKEN,
        )
        tl.store(
            scale_out + token_start + slot_offsets,
            scale,
            slot_offsets < valid_tokens,
        )


@triton.jit
def _gather_page_tiles(
    buf,
    scale_buffer,
    page_indices,
    k_out,
    scale_out,
    seq_len,
    tile_count,
    SLOTS_PER_PAGE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    TILE_TOKENS: tl.constexpr,
    WORDS_PER_TOKEN: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    PERSISTENT: tl.constexpr,
    FULL_TILES: tl.constexpr,
    USE_TLE: tl.constexpr = False,
):
    first_tile = tl.program_id(0)
    # Each physical program walks independent tiles at a fixed grid stride.
    if PERSISTENT:
        for tile_id in range(first_tile, tile_count, tl.num_programs(0)):
            _copy_page_tile(
                buf,
                scale_buffer,
                page_indices,
                k_out,
                scale_out,
                seq_len,
                tile_id,
                SLOTS_PER_PAGE,
                PAGE_BYTES,
                TILE_TOKENS,
                WORDS_PER_TOKEN,
                TILES_PER_PAGE,
                FULL_TILES,
                USE_TLE,
            )
    else:
        _copy_page_tile(
            buf,
            scale_buffer,
            page_indices,
            k_out,
            scale_out,
            seq_len,
            first_tile,
            SLOTS_PER_PAGE,
            PAGE_BYTES,
            TILE_TOKENS,
            WORDS_PER_TOKEN,
            TILES_PER_PAGE,
            FULL_TILES,
            USE_TLE,
        )


def _check_contiguous(buf, page_indices, k_out, scale_out):
    assert buf.is_contiguous()
    assert page_indices.is_contiguous()
    assert k_out.is_contiguous()
    assert scale_out.is_contiguous()


def _launch_page_tiles(
    pool,
    buf,
    page_indices,
    seq_len,
    k_out,
    scale_out,
    *,
    tile_tokens,
    wide=True,
    grid_limit=None,
    specialize=False,
    use_tle: bool = False,
    **options,
):
    slots_per_page = pool.slots_per_page
    tiles_per_page = triton.cdiv(slots_per_page, tile_tokens)
    full_pages, tail = divmod(seq_len, slots_per_page)
    tile_count = full_pages * tiles_per_page + triton.cdiv(tail, tile_tokens)
    grid = tile_count if grid_limit is None else min(tile_count, grid_limit)
    word_aligned = wide and k_out.data_ptr() % 4 == 0
    dtype = torch.int32 if word_aligned else torch.int8
    _gather_page_tiles[(grid,)](
        buf.view(dtype),
        buf.view(torch.float32),
        page_indices,
        k_out.view(dtype),
        scale_out,
        seq_len,
        tile_count,
        slots_per_page,
        buf.shape[1],
        tile_tokens,
        32 if word_aligned else 128,
        tiles_per_page,
        grid < tile_count,
        specialize
        and slots_per_page % tile_tokens == 0
        and seq_len % tile_tokens == 0,
        use_tle,
        **options,
    )


@triton.jit
def _gather_single_token(
    buf,
    scale_buffer,
    page_indices,
    k_out,
    scale_out,
    SLOTS_PER_PAGE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    WORDS_PER_TOKEN: tl.constexpr,
):
    physical_page = tl.load(page_indices).to(tl.int64)
    slot_offsets = tl.arange(0, WORDS_PER_TOKEN)
    key_buf = tle.dsa.alloc(
        [WORDS_PER_TOKEN], buf.dtype.element_ty, tle.dsa.ascend.UB
    )
    tle.dsa.copy(
        buf
        + physical_page * (PAGE_BYTES * WORDS_PER_TOKEN // 128)
        + slot_offsets,
        key_buf,
        [WORDS_PER_TOKEN],
    )
    tl.store(k_out + slot_offsets, tle.dsa.to_tensor(key_buf))
    scale = tl.load(
        scale_buffer + physical_page * (PAGE_BYTES // 4) + SLOTS_PER_PAGE * 32
    )
    tl.store(scale_out, scale)


def _launch_single(pool, buf, page_indices, k_out, scale_out):
    wide = k_out.data_ptr() % 4 == 0
    dtype = torch.int32 if wide else torch.int8
    _gather_single_token[(1,)](
        buf.view(dtype),
        buf.view(torch.float32),
        page_indices,
        k_out.view(dtype),
        scale_out,
        pool.slots_per_page,
        buf.shape[1],
        32 if wide else 128,
    )


def gather_index_k_scale_prefix_into(
    pool,
    buf: torch.Tensor,
    page_indices: torch.Tensor,
    seq_len: int,
    k_out: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    if seq_len == 0:
        return
    version = _get_version()
    _check_contiguous(buf, page_indices, k_out, scale_out)
    slots_per_page = pool.slots_per_page
    tile_tokens = triton.next_power_of_2(slots_per_page)
    grid_limit = 40 if seq_len <= 4096 else 80
    if version == "v0":
        return _launch_page_tiles(
            pool,
            buf,
            page_indices,
            seq_len,
            k_out,
            scale_out,
            tile_tokens=tile_tokens,
            grid_limit=grid_limit,
            specialize=True,
            use_tle=False,
        )
    if seq_len == 1:
        return _launch_single(pool, buf, page_indices, k_out, scale_out)
    return _launch_page_tiles(
        pool,
        buf,
        page_indices,
        seq_len,
        k_out,
        scale_out,
        tile_tokens=tile_tokens,
        grid_limit=grid_limit,
        specialize=True,
        use_tle=slots_per_page != tile_tokens,
    )


__all__ = ["gather_index_k_scale_prefix_into"]

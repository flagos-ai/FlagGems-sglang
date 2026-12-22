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

import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

_get_env_bytes = os.environb.__getitem__


@triton.jit
def _lengths_dsa(
    extend_lens_ptr,
    request_indices,
    num_requests,
    BLOCK_REQUESTS: tl.constexpr,
    INTER_NO_ALIAS: tl.constexpr = False,
):
    lengths_buffer = tle.dsa.alloc(
        [BLOCK_REQUESTS], extend_lens_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    if INTER_NO_ALIAS:
        with tle.dsa.hint(inter_no_alias=True):
            tle.dsa.copy(
                extend_lens_ptr + request_indices,
                lengths_buffer,
                [num_requests],
            )
    else:
        tle.dsa.copy(
            extend_lens_ptr + request_indices, lengths_buffer, [num_requests]
        )
    loaded_lengths = tle.dsa.to_tensor(lengths_buffer)
    return tl.where(request_indices < num_requests, loaded_lengths, 0).to(
        tl.int32
    )


@triton.jit
def _gather_i32(value, index):
    return tl.gather(value.to(tl.float32, bitcast=True), index, 0).to(
        tl.int32, bitcast=True
    )


@triton.jit(do_not_specialize=["num_requests", "total_tokens"])
def _position_flat(
    extend_lens_ptr,
    start_offsets_ptr,
    prefix_words_ptr,
    position_words_ptr,
    num_requests,
    total_tokens,
    PREFIX_IS_INT64: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    USE_DSA: tl.constexpr,
    FULL_REQUEST_BLOCK: tl.constexpr,
    INTER_NO_ALIAS: tl.constexpr = False,
):
    token_tile = tl.program_id(0)
    request_indices = tl.arange(0, BLOCK_REQUESTS)
    # Use the bucket extent for a full batch so DSA can copy a fixed-size tile.
    valid_requests = BLOCK_REQUESTS if FULL_REQUEST_BLOCK else num_requests
    if USE_DSA:
        request_lengths = _lengths_dsa(
            extend_lens_ptr,
            request_indices,
            valid_requests,
            BLOCK_REQUESTS,
            INTER_NO_ALIAS,
        )
    else:
        request_lengths = tl.load(
            extend_lens_ptr + request_indices,
            request_indices < valid_requests,
            other=0,
        ).to(tl.int32)
    request_ends = tl.cumsum(request_lengths, 0).to(tl.int32)
    if token_tile == 0:
        tl.store(
            start_offsets_ptr + request_indices,
            request_ends - request_lengths,
            request_indices < valid_requests,
        )
    prefix_low = tl.full((BLOCK_REQUESTS,), 0, tl.int32)
    prefix_high = tl.full((BLOCK_REQUESTS,), 0, tl.int32)
    if HAS_PREFIX:
        if PREFIX_IS_INT64:
            prefix_low = tl.load(
                prefix_words_ptr + request_indices * 2,
                request_indices < valid_requests,
                other=0,
            )
            prefix_high = tl.load(
                prefix_words_ptr + request_indices * 2 + 1,
                request_indices < valid_requests,
                other=0,
            )
        else:
            prefix_low = tl.load(
                prefix_words_ptr + request_indices,
                request_indices < valid_requests,
                other=0,
            )
            prefix_high = prefix_low >> 31
    tile_start = token_tile * BLOCK_TOKENS
    token_indices = tile_start + tl.arange(0, BLOCK_TOKENS)
    search_low = tl.full((BLOCK_TOKENS,), 0, tl.int32)
    search_high = tl.full((BLOCK_TOKENS,), valid_requests, tl.int32)
    # Search depth is tied to the padded batch size.
    for _ in tl.static_range(SEARCH_STEPS):
        search_mid = (search_low + search_high) // 2
        mid_request_end = _gather_i32(
            request_ends, tl.minimum(search_mid, valid_requests - 1)
        )
        search_right = token_indices >= mid_request_end
        search_active = search_low < search_high
        search_low = tl.where(
            search_active & search_right, search_mid + 1, search_low
        )
        search_high = tl.where(
            search_active & ~search_right, search_mid, search_high
        )
    request_for_token = tl.minimum(search_low, valid_requests - 1)
    previous_request = tl.maximum(request_for_token - 1, 0)
    request_start = tl.where(
        request_for_token == 0, 0, _gather_i32(request_ends, previous_request)
    )
    token_prefix_low = _gather_i32(prefix_low, request_for_token)
    token_prefix_high = _gather_i32(prefix_high, request_for_token)
    result_low = token_prefix_low + token_indices - request_start
    carry = (token_prefix_low < 0) & (result_low >= 0)
    result_high = tl.where(carry, token_prefix_high + 1, token_prefix_high)
    position_words = tl.reshape(
        tl.join(result_low, result_high), (2 * BLOCK_TOKENS,)
    )
    word_indices = tile_start * 2 + tl.arange(0, 2 * BLOCK_TOKENS)
    tl.store(
        position_words_ptr + word_indices,
        position_words,
        word_indices < total_tokens * 2,
    )


@triton.jit
def _position_single(
    extend_lens_ptr,
    start_offsets_ptr,
    prefix_words_ptr,
    position_words_ptr,
    HAS_PREFIX: tl.constexpr,
    PREFIX_IS_INT64: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    USE_DSA: tl.constexpr,
    INTER_NO_ALIAS: tl.constexpr = False,
):
    token_tile = tl.program_id(0)
    if USE_DSA:
        length_values = _lengths_dsa(
            extend_lens_ptr, tl.arange(0, 8), 1, 8, INTER_NO_ALIAS
        )
        request_length = tl.sum(length_values, 0)
    else:
        request_length = tl.load(extend_lens_ptr).to(tl.int32)
    if token_tile == 0:
        tl.store(start_offsets_ptr, 0)
    prefix_low = tl.full((), 0, tl.int32)
    prefix_high = tl.full((), 0, tl.int32)
    if HAS_PREFIX:
        prefix_low = tl.load(prefix_words_ptr)
        if PREFIX_IS_INT64:
            prefix_high = tl.load(prefix_words_ptr + 1)
        else:
            prefix_high = prefix_low >> 31
    tile_start = token_tile * BLOCK_TOKENS
    token_indices = tile_start + tl.arange(0, BLOCK_TOKENS)
    result_low = prefix_low + token_indices
    high_vector = tl.full((BLOCK_TOKENS,), 0, tl.int32) + prefix_high
    low_vector = tl.full((BLOCK_TOKENS,), 0, tl.int32) + prefix_low
    carry = (low_vector < 0) & (result_low >= 0)
    result_high = tl.where(carry, high_vector + 1, high_vector)
    position_words = tl.reshape(
        tl.join(result_low, result_high), (2 * BLOCK_TOKENS,)
    )
    word_indices = tile_start * 2 + tl.arange(0, 2 * BLOCK_TOKENS)
    tl.store(
        position_words_ptr + word_indices,
        position_words,
        word_indices < request_length * 2,
    )


@triton.jit(do_not_specialize=["num_requests"])
def _position_rows32(
    prefix_lens_ptr,
    extend_lens_ptr,
    positions_ptr,
    start_offsets_ptr,
    num_requests,
    BLOCK_REQUESTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    TILES_PER_REQUEST: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    USE_DSA: tl.constexpr,
    INTER_NO_ALIAS: tl.constexpr = False,
):
    request_idx = tl.program_id(0)
    token_tile = tl.program_id(1)
    request_indices = tl.arange(0, BLOCK_REQUESTS)
    if USE_DSA:
        request_lengths = _lengths_dsa(
            extend_lens_ptr,
            request_indices,
            num_requests,
            BLOCK_REQUESTS,
            INTER_NO_ALIAS,
        )
    else:
        request_lengths = tl.load(
            extend_lens_ptr + request_indices,
            request_indices < num_requests,
            other=0,
        )
    request_start = tl.sum(
        tl.where(request_indices < request_idx, request_lengths, 0), 0
    )
    request_length = tl.load(extend_lens_ptr + request_idx)
    prefix_length = tl.full((), 0, tl.int32)
    if HAS_PREFIX:
        prefix_length = tl.load(prefix_lens_ptr + request_idx)
    if token_tile == 0:
        tl.store(start_offsets_ptr + request_idx, request_start)
    if prefix_length <= 2147483647 - request_length:
        for tile_start in range(
            token_tile * BLOCK_TOKENS,
            request_length,
            TILES_PER_REQUEST * BLOCK_TOKENS,
        ):
            token_offsets = tile_start + tl.arange(0, BLOCK_TOKENS)
            tl.store(
                positions_ptr + request_start + token_offsets,
                prefix_length + token_offsets,
                token_offsets < request_length,
            )
    else:
        for tile_start in range(
            token_tile * BLOCK_TOKENS,
            request_length,
            TILES_PER_REQUEST * BLOCK_TOKENS,
        ):
            token_offsets = tile_start + tl.arange(0, BLOCK_TOKENS)
            position_values = prefix_length.to(tl.int64) + token_offsets.to(
                tl.int64
            )
            tl.store(
                positions_ptr + request_start + token_offsets,
                position_values,
                token_offsets < request_length,
            )


@triton.jit
def _store_short_positions(
    positions_ptr, request_start, token_offsets, request_length, prefix_length
):
    if prefix_length <= 2147483647 - (request_length - 1):
        tl.store(
            positions_ptr + request_start + token_offsets,
            prefix_length + token_offsets,
            token_offsets < request_length,
        )
    else:
        position_values = prefix_length.to(tl.int64) + token_offsets.to(
            tl.int64
        )
        tl.store(
            positions_ptr + request_start + token_offsets,
            position_values,
            token_offsets < request_length,
        )


@triton.jit(
    do_not_specialize=["num_requests", "total_tokens", "prefix_stride"]
)
def _position_small_batch(
    prefix_lens_ptr,
    extend_lens_ptr,
    positions_ptr,
    start_offsets_ptr,
    num_requests,
    total_tokens,
    prefix_stride,
    HAS_PREFIX: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    ZERO_TOKENS: tl.constexpr,
    SINGLE_REQUEST: tl.constexpr,
    SERIAL_SCAN: tl.constexpr,
    SINGLE_TOKEN_TILE: tl.constexpr,
    USE_DSA: tl.constexpr = True,
    INTER_NO_ALIAS: tl.constexpr = False,
):
    program_idx = tl.program_id(0)
    if ZERO_TOKENS:
        request_indices = tl.arange(0, BLOCK_REQUESTS)
        tl.store(
            start_offsets_ptr + request_indices,
            0,
            request_indices < num_requests,
        )
    elif SINGLE_REQUEST:
        token_offsets = program_idx * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        if HAS_PREFIX:
            prefix_length = tl.load(prefix_lens_ptr)
            _store_short_positions(
                positions_ptr, 0, token_offsets, total_tokens, prefix_length
            )
        else:
            tl.store(
                positions_ptr + token_offsets,
                token_offsets,
                token_offsets < total_tokens,
            )
        if program_idx == 0:
            tl.store(start_offsets_ptr, 0)
    else:
        request_length = tl.load(extend_lens_ptr + program_idx)
        request_start = tl.full((), 0, tl.int32)
        if SERIAL_SCAN:
            for preceding_request in range(program_idx):
                request_start += tl.load(extend_lens_ptr + preceding_request)
        else:
            request_indices = tl.arange(0, BLOCK_REQUESTS)
            if USE_DSA:
                loaded_lengths = _lengths_dsa(
                    extend_lens_ptr,
                    request_indices,
                    num_requests,
                    BLOCK_REQUESTS,
                    INTER_NO_ALIAS,
                )
                request_start = tl.sum(
                    tl.where(request_indices < program_idx, loaded_lengths, 0),
                    0,
                )
            else:
                request_start = tl.sum(
                    tl.load(
                        extend_lens_ptr + request_indices,
                        request_indices < program_idx,
                        other=0,
                    ),
                    0,
                )
        prefix_length = tl.full((), 0, tl.int32)
        if HAS_PREFIX:
            prefix_length = tl.load(
                prefix_lens_ptr + program_idx * prefix_stride
            )
        token_lanes = tl.arange(0, BLOCK_TOKENS)
        if SINGLE_TOKEN_TILE:
            _store_short_positions(
                positions_ptr,
                request_start,
                token_lanes,
                request_length,
                prefix_length,
            )
        else:
            for token_tile in range(tl.cdiv(request_length, BLOCK_TOKENS)):
                token_offsets = token_tile * BLOCK_TOKENS + token_lanes
                _store_short_positions(
                    positions_ptr,
                    request_start,
                    token_offsets,
                    request_length,
                    prefix_length,
                )
        tl.store(start_offsets_ptr + program_idx, request_start)


def _launch(prefix_lengths, extend_lengths, total_tokens, version):
    num_requests = extend_lengths.numel()
    # Normalize strided int64 loads and bound the Ascend UB allocation.
    if num_requests > 1024 or extend_lengths.stride(0) != 1:
        extend_lengths = extend_lengths.to(torch.int32).contiguous()
    positions = torch.empty(
        total_tokens, dtype=torch.int64, device=extend_lengths.device
    )
    start_offsets = torch.empty(
        num_requests, dtype=torch.int32, device=extend_lengths.device
    )
    if not num_requests:
        return positions, start_offsets

    input_is_i32 = prefix_lengths.dtype == extend_lengths.dtype == torch.int32
    request_block = max(8, triton.next_power_of_2(num_requests))
    has_prefix = prefix_lengths.numel() == num_requests
    use_tle = version in ("v1", "v2")
    inter_no_alias = version == "v2"
    v2_options = {"multibuffer": False} if version == "v2" else {}
    if (
        use_tle
        and num_requests <= 64
        and total_tokens <= 8192
        and input_is_i32
    ):
        if num_requests == 1 or total_tokens <= 32:
            token_block = min(
                1024, triton.next_power_of_2(max(total_tokens, 1))
            )
        else:
            mean_request_length = triton.cdiv(total_tokens, num_requests)
            token_block = min(
                512, triton.next_power_of_2(max(32, mean_request_length))
            )
        num_programs = (
            max(1, triton.cdiv(total_tokens, token_block))
            if num_requests == 1
            else num_requests
        )
        _position_small_batch[(num_programs,)](
            prefix_lengths,
            extend_lengths,
            positions,
            start_offsets,
            num_requests,
            total_tokens,
            prefix_lengths.stride(0),
            has_prefix,
            request_block,
            token_block,
            total_tokens == 0,
            num_requests == 1,
            num_requests <= 16,
            total_tokens <= token_block,
            True,
            inter_no_alias,
            **v2_options,
        )
        return positions, start_offsets

    use_request_tiles = (
        input_is_i32
        and num_requests <= 1024
        and total_tokens >= 8192
        and (num_requests < 128 or total_tokens >= 128 * num_requests)
    )
    if use_request_tiles:
        max_token_block = 1024 if use_tle else 256
    else:
        max_token_block = 2048 if use_tle and total_tokens >= 8192 else 1024
    if num_requests > 1024:
        max_token_block = 32
    token_block = min(
        max_token_block, max(8, triton.next_power_of_2(max(1, total_tokens)))
    )
    token_tiles = max(1, triton.cdiv(total_tokens, token_block))
    contiguous_prefix = (
        prefix_lengths.clone(memory_format=torch.contiguous_format)
        if prefix_lengths.stride(0) != 1
        else prefix_lengths
    )
    if use_request_tiles:
        tiles_per_request = max(
            1, min(triton.cdiv(total_tokens, token_block), 32 // num_requests)
        )
        _position_rows32[(num_requests, tiles_per_request)](
            contiguous_prefix,
            extend_lengths,
            positions,
            start_offsets,
            num_requests,
            request_block,
            token_block,
            tiles_per_request,
            has_prefix,
            use_tle,
            inter_no_alias,
            **v2_options,
        )
        return positions, start_offsets

    prefix_words = contiguous_prefix.view(torch.int32)
    output_words = positions.view(torch.int32)
    if num_requests == 1:
        _position_single[(token_tiles,)](
            extend_lengths,
            start_offsets,
            prefix_words,
            output_words,
            has_prefix,
            prefix_lengths.dtype == torch.int64,
            token_block,
            use_tle,
            inter_no_alias,
            **v2_options,
        )
        return positions, start_offsets

    _position_flat[(token_tiles,)](
        extend_lengths,
        start_offsets,
        prefix_words,
        output_words,
        num_requests,
        total_tokens,
        prefix_lengths.dtype == torch.int64,
        has_prefix,
        request_block,
        token_block,
        request_block.bit_length(),
        use_tle,
        num_requests == request_block,
        inter_no_alias,
        **v2_options,
    )
    return positions, start_offsets


def compute_position_triton(
    extend_prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_sum: int,
):
    """Return int64 packed positions and int32 exclusive sequence starts.

    GET_FLAGGEMS_VERSION selects v0 (Triton), v1 (TLE), or v2
    (TLE with specialized block widths). Inputs contain nonnegative lengths and
    their Python integer sum; the packed output fits int32 indexing.
    """
    if extend_seq_lens_sum == 0 and extend_seq_lens.numel() == 0:
        try:
            empty_version = _get_env_bytes(b"GET_FLAGGEMS_VERSION")
        except KeyError:
            empty_version = b"v2"
        if empty_version not in (b"v2", b"v1", b"v0"):
            raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1, or v2")
        return (
            extend_seq_lens.new_empty(0, dtype=torch.int64),
            extend_seq_lens.new_empty(0, dtype=torch.int32),
        )
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v2")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1, or v2")
    return _launch(
        extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum, version
    )


__all__ = ["compute_position_triton"]

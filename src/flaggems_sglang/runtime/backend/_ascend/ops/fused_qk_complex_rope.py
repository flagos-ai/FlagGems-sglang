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

import torch
import triton
import triton.language as tl

# One program per Ascend vector core keeps every streamed block on its own
# core; the multi-block schedules below measured best with this width.
_NUM_CORES = 48
# Per-token tiles up to this many 32-bit words are unpacked as a flat vector;
# wider ones keep the (heads, head_dim/2) shape so the frequency broadcast
# stays implicit instead of being materialised.
_SMALL_TILE_WORDS = 1024


@triton.jit
def _fused_qk_complex_rope_pack_real(value):
    return (
        value.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.uint32) & 65535
    )


@triton.jit
def _fused_qk_complex_rope_pack_imag(value):
    return value.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.uint32) << 16


@triton.jit
def _fused_qk_complex_rope_unpack_real(words):
    return (words << 16).to(tl.float32, bitcast=True)


@triton.jit
def _fused_qk_complex_rope_unpack_imag(words):
    return (words & 4294901760).to(tl.float32, bitcast=True)


@triton.jit
def _fused_qk_complex_rope_rotate_tensor(
    src: tl.pointer_type(tl.uint32),
    dst: tl.pointer_type(tl.uint32),
    freqs_ptr: tl.pointer_type(tl.float32),
    NUM_TOKENS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    WORDS_PER_TOKEN: tl.constexpr,
    SMALL_TILE_WORDS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    program_id,
):
    """Rotate one contiguous (NUM_TOKENS, NUM_HEADS, 2*HALF) tensor src->dst.

    A whole token of interleaved (real, imag) bf16 pairs is one contiguous
    word vector, so every load and store is unit stride. The per-token
    frequency row is expanded across the heads in registers instead of being
    re-read per head.
    """
    if WORDS_PER_TOKEN <= SMALL_TILE_WORDS:
        token_words = tl.arange(0, WORDS_PER_TOKEN)
        pair = tl.arange(0, HALF)
        for token in range(program_id, NUM_TOKENS, NUM_PROGRAMS):
            freq_base = token * (2 * HALF)
            freq_real = tl.load(freqs_ptr + freq_base + 2 * pair)
            freq_imag = tl.load(freqs_ptr + freq_base + 2 * pair + 1)
            freq_real = tl.reshape(
                tl.broadcast_to(freq_real[None, :], (NUM_HEADS, HALF)),
                (WORDS_PER_TOKEN,),
            )
            freq_imag = tl.reshape(
                tl.broadcast_to(freq_imag[None, :], (NUM_HEADS, HALF)),
                (WORDS_PER_TOKEN,),
            )
            base = token * WORDS_PER_TOKEN
            words = tl.load(src + base + token_words)
            real = _fused_qk_complex_rope_unpack_real(words)
            imag = _fused_qk_complex_rope_unpack_imag(words)
            out_real = real * freq_real - imag * freq_imag
            out_imag = imag * freq_real + real * freq_imag
            packed = _fused_qk_complex_rope_pack_real(
                out_real
            ) | _fused_qk_complex_rope_pack_imag(out_imag)
            tl.store(dst + base + token_words, packed)
    else:
        # Wide heads: a (NUM_HEADS, HALF) tile keeps the broadcast implicit.
        pair = tl.arange(0, HALF)
        head = tl.arange(0, NUM_HEADS)
        for token in range(program_id, NUM_TOKENS, NUM_PROGRAMS):
            freq_base = token * (2 * HALF)
            freq_real = tl.load(freqs_ptr + freq_base + 2 * pair)
            freq_imag = tl.load(freqs_ptr + freq_base + 2 * pair + 1)
            base = token * WORDS_PER_TOKEN
            words = tl.load(src + base + head[:, None] * HALF + pair[None, :])
            real = _fused_qk_complex_rope_unpack_real(words)
            imag = _fused_qk_complex_rope_unpack_imag(words)
            out_real = real * freq_real[None, :] - imag * freq_imag[None, :]
            out_imag = imag * freq_real[None, :] + real * freq_imag[None, :]
            packed = _fused_qk_complex_rope_pack_real(
                out_real
            ) | _fused_qk_complex_rope_pack_imag(out_imag)
            tl.store(dst + base + head[:, None] * HALF + pair[None, :], packed)


@triton.jit
def _fused_qk_complex_rope_even_kernel(
    q_ptr: tl.pointer_type(tl.uint32),
    k_ptr: tl.pointer_type(tl.uint32),
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr: tl.pointer_type(tl.uint32),
    k_out_ptr: tl.pointer_type(tl.uint32),
    NUM_TOKENS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    WORDS_PER_TOKEN: tl.constexpr,
    SMALL_TILE_WORDS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    groups: tl.constexpr = NUM_PROGRAMS // 2
    program_id = tl.program_id(0)
    if program_id < groups:
        _fused_qk_complex_rope_rotate_tensor(
            q_ptr,
            q_out_ptr,
            freqs_ptr,
            NUM_TOKENS,
            NUM_HEADS,
            HALF,
            WORDS_PER_TOKEN,
            SMALL_TILE_WORDS,
            groups,
            program_id,
        )
    else:
        _fused_qk_complex_rope_rotate_tensor(
            k_ptr,
            k_out_ptr,
            freqs_ptr,
            NUM_TOKENS,
            NUM_HEADS,
            HALF,
            WORDS_PER_TOKEN,
            SMALL_TILE_WORDS,
            groups,
            program_id - groups,
        )


@triton.jit
def _fused_qk_complex_rope_strided_rotate(
    src,
    dst,
    freqs_ptr: tl.pointer_type(tl.float32),
    NUM_ROWS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    TOKEN_DIMS: tl.constexpr,
    TOKEN_STRIDES: tl.constexpr,
    STRIDE_DIM: tl.constexpr,
    FREQ_STRIDE_PAIR: tl.constexpr,
    FREQ_TOKEN_STRIDES: tl.constexpr,
    program_id,
):
    """Rotate one possibly strided (..., NUM_HEADS, HEAD_DIM) tensor.

    One program row is a (token, head) pair; its real and imaginary lanes are
    loaded with element stride ``STRIDE_DIM`` so packed QKV views work too.
    ``TOKEN_DIMS``/``TOKEN_STRIDES`` describe the leading (token) axes of the
    input and of the ``(..., HALF, 2)`` frequency view. The tensor is read and
    written in its own dtype and the product runs in float32, which matches
    the reference for fp16, bf16 and fp32 alike. Every offset is int64 so a
    strided input whose flattened size passes 2^31 cannot wrap.
    """
    pair = tl.arange(0, HALF).to(tl.int64)
    for row_index in range(program_id, NUM_ROWS, NUM_PROGRAMS):
        row = row_index.to(tl.int64)
        head = row % NUM_HEADS
        token_index = row // NUM_HEADS
        in_base = head * STRIDE_HEAD
        freq_base = tl.zeros((), tl.int64)
        for axis in tl.static_range(len(TOKEN_DIMS) - 1, -1, -1):
            coord = token_index % TOKEN_DIMS[axis]
            token_index = token_index // TOKEN_DIMS[axis]
            in_base += coord * TOKEN_STRIDES[axis]
            freq_base += coord * FREQ_TOKEN_STRIDES[axis]
        real = tl.load(src + in_base + 2 * pair * STRIDE_DIM).to(tl.float32)
        imag = tl.load(src + in_base + (2 * pair + 1) * STRIDE_DIM).to(
            tl.float32
        )
        # The complex (..., HALF) axis may itself be strided in the caller's
        # view, so index it with the view's own stride rather than assuming
        # packed pairs.
        freq_real = tl.load(freqs_ptr + freq_base + pair * FREQ_STRIDE_PAIR)
        freq_imag = tl.load(
            freqs_ptr + freq_base + pair * FREQ_STRIDE_PAIR + 1
        )
        out_real = real * freq_real - imag * freq_imag
        out_imag = imag * freq_real + real * freq_imag
        out_base = row * HEAD_DIM
        tl.store(dst + out_base + 2 * pair, out_real.to(dst.dtype.element_ty))
        tl.store(
            dst + out_base + 2 * pair + 1, out_imag.to(dst.dtype.element_ty)
        )


@triton.jit
def _fused_qk_complex_rope_strided_kernel(
    q_ptr,
    k_ptr,
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr,
    k_out_ptr,
    NUM_ROWS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKEN_DIMS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    Q_STRIDE_HEAD: tl.constexpr,
    K_STRIDE_HEAD: tl.constexpr,
    Q_TOKEN_STRIDES: tl.constexpr,
    K_TOKEN_STRIDES: tl.constexpr,
    FREQ_TOKEN_STRIDES: tl.constexpr,
    Q_STRIDE_DIM: tl.constexpr,
    K_STRIDE_DIM: tl.constexpr,
    FREQ_STRIDE_PAIR: tl.constexpr,
):
    groups: tl.constexpr = NUM_PROGRAMS // 2
    program_id = tl.program_id(0)
    if program_id < groups:
        _fused_qk_complex_rope_strided_rotate(
            q_ptr,
            q_out_ptr,
            freqs_ptr,
            NUM_ROWS,
            NUM_HEADS,
            HALF,
            HEAD_DIM,
            groups,
            Q_STRIDE_HEAD,
            TOKEN_DIMS,
            Q_TOKEN_STRIDES,
            Q_STRIDE_DIM,
            FREQ_STRIDE_PAIR,
            FREQ_TOKEN_STRIDES,
            program_id,
        )
    else:
        _fused_qk_complex_rope_strided_rotate(
            k_ptr,
            k_out_ptr,
            freqs_ptr,
            NUM_ROWS,
            NUM_HEADS,
            HALF,
            HEAD_DIM,
            groups,
            K_STRIDE_HEAD,
            TOKEN_DIMS,
            K_TOKEN_STRIDES,
            K_STRIDE_DIM,
            FREQ_STRIDE_PAIR,
            FREQ_TOKEN_STRIDES,
            program_id - groups,
        )


def _fused_qk_complex_rope_is_even_fast_path(q, k, head_dim):
    """bf16 tensors whose (real, imag) bf16 pairs can be packed as words.

    Checks only dtype and pair alignment; the caller is responsible for the
    contiguity requirement (the even kernel reads/writes unit-stride).
    The packed kernels reinterpret two adjacent bf16 values as one 32-bit
    word, so the head dim must be even and the storage base 2-element aligned.
    """
    return (
        head_dim % 2 == 0
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and q.storage_offset() % 2 == 0
        and k.storage_offset() % 2 == 0
    )


def _fused_qk_complex_rope_launch_even(
    q, k, freqs_cis, q_out, k_out, num_tokens, num_heads, head_dim
):
    num_programs = 2 * min(num_tokens, _NUM_CORES // 2)
    _fused_qk_complex_rope_even_kernel.run(
        q.data_ptr(),
        k.data_ptr(),
        freqs_cis.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        num_tokens,
        num_heads,
        head_dim // 2,
        num_heads * (head_dim // 2),
        _SMALL_TILE_WORDS,
        num_programs,
        grid=(num_programs,),
        warmup=False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q_out, k_out


def _fused_qk_complex_rope_compute_strided(
    q,
    k,
    freqs_cis,
):
    num_heads, head_dim = q.shape[-2:]
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    num_rows = q.numel() // head_dim
    if not num_rows:
        return (q_out, k_out)
    if head_dim % 2:
        # Odd head dims cannot be split into (real, imag) pairs, which the
        # rotation needs; the reference would also reject them, so copy the
        # inputs rather than return uninitialised buffers.
        q_out.copy_(q)
        k_out.copy_(k)
        return (q_out, k_out)
    freqs_real = torch.view_as_real(freqs_cis)
    token_dims = tuple(q.shape[:-2])
    freq_dims = tuple(freqs_real.shape[:-2])
    # The frequency view must broadcast over the trailing (head, dim) axes.
    freq_strides = ()
    for axis in range(len(token_dims) - 1, -1, -1):
        if axis < len(freq_dims) and freq_dims[axis] == token_dims[axis]:
            freq_strides = (freqs_real.stride(axis),) + freq_strides
        else:
            freq_strides = (0,) + freq_strides
    num_programs = 2 * min(num_rows, _NUM_CORES)
    # The fallback reads and writes in the tensor's own dtype (fp16, bf16
    # or fp32), so no uint16 reinterpretation is needed; an unsupported
    # dtype is widened to float32 for the arithmetic, as the reference does.
    work_dtype = (
        q.dtype
        if q.dtype in (torch.float16, torch.bfloat16)
        else torch.float32
    )
    q_work = q if q.dtype == work_dtype else q.to(work_dtype)
    k_work = k if k.dtype == work_dtype else k.to(work_dtype)
    q_out_work = q_out if q_out.dtype == work_dtype else q_out.to(work_dtype)
    k_out_work = k_out if k_out.dtype == work_dtype else k_out.to(work_dtype)
    _fused_qk_complex_rope_strided_kernel.run(
        q_work,
        k_work,
        freqs_real,
        q_out_work,
        k_out_work,
        num_rows,
        num_heads,
        head_dim // 2,
        head_dim,
        token_dims,
        num_programs,
        q_work.stride(-2),
        k_work.stride(-2),
        tuple(q_work.stride()[: q_work.dim() - 2]),
        tuple(k_work.stride()[: k_work.dim() - 2]),
        freq_strides,
        q_work.stride(-1),
        k_work.stride(-1),
        freqs_real.stride(-2),
        grid=(num_programs,),
        warmup=False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if q_out_work is not q_out:
        q_out.copy_(q_out_work)
        k_out.copy_(k_out_work)
    return (q_out, k_out)


@triton.jit
def _fused_qk_complex_rope_to_bf16_bits(value):
    return (
        value.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    )


@triton.jit
def _fused_qk_complex_rope_packed_tokens_kernel(
    q_ptr: tl.pointer_type(tl.uint32),
    k_ptr: tl.pointer_type(tl.uint32),
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr: tl.pointer_type(tl.uint32),
    k_out_ptr: tl.pointer_type(tl.uint32),
    METADATA: tl.constexpr,
):
    NUM_TOKENS: tl.constexpr = METADATA[0]
    NUM_HEADS: tl.constexpr = METADATA[1]
    HEAD_DIM: tl.constexpr = METADATA[2]
    BLOCK_TOKENS: tl.constexpr = METADATA[3]
    NUM_PROGRAMS: tl.constexpr = METADATA[4]
    USE_INT64: tl.constexpr = METADATA[5]
    index = tl.arange(0, NUM_HEADS * HEAD_DIM // 2)
    dim_offsets = tl.arange(0, HEAD_DIM)
    program_id = tl.program_id(0)
    if USE_INT64:
        program_id = program_id.to(tl.int64)
    for block_index in range(
        program_id, tl.cdiv(NUM_TOKENS, BLOCK_TOKENS), NUM_PROGRAMS
    ):
        token = block_index * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        position = (
            token[:, None] * (NUM_HEADS * HEAD_DIM // 2) + index[None, :]
        )
        freq_ptr = freqs_ptr + token[:, None] * HEAD_DIM + dim_offsets[None, :]
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            q_bits = tl.load(q_ptr + position)
            k_bits = tl.load(k_ptr + position)
            freq_values = tl.load(freq_ptr)
        else:
            q_bits = tl.load(q_ptr + position, token[:, None] < NUM_TOKENS, 0)
            k_bits = tl.load(k_ptr + position, token[:, None] < NUM_TOKENS, 0)
            freq_values = tl.load(freq_ptr, token[:, None] < NUM_TOKENS, 0)
        q_real = (q_bits << 16).to(tl.float32, bitcast=True)
        q_imag = (q_bits & 4294901760).to(tl.float32, bitcast=True)
        k_real = (k_bits << 16).to(tl.float32, bitcast=True)
        k_imag = (k_bits & 4294901760).to(tl.float32, bitcast=True)
        freq_real, freq_imag = tl.split(
            tl.reshape(freq_values, (BLOCK_TOKENS, HEAD_DIM // 2, 2))
        )
        freq_real = tl.reshape(
            tl.broadcast_to(
                freq_real[:, None, :], (BLOCK_TOKENS, NUM_HEADS, HEAD_DIM // 2)
            ),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2),
        )
        freq_imag = tl.reshape(
            tl.broadcast_to(
                freq_imag[:, None, :], (BLOCK_TOKENS, NUM_HEADS, HEAD_DIM // 2)
            ),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2),
        )
        q_out_real = q_real * freq_real - q_imag * freq_imag
        q_out_imag = q_imag * freq_real + q_real * freq_imag
        k_out_real = k_real * freq_real - k_imag * freq_imag
        k_out_imag = k_imag * freq_real + k_real * freq_imag
        q_out_offsets = (
            _fused_qk_complex_rope_to_bf16_bits(q_out_real)
            | q_out_imag.to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
            .to(tl.int32)
            << 16
        )
        k_out_offsets = (
            _fused_qk_complex_rope_to_bf16_bits(k_out_real)
            | k_out_imag.to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
            .to(tl.int32)
            << 16
        )
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            tl.store(q_out_ptr + position, q_out_offsets)
            tl.store(k_out_ptr + position, k_out_offsets)
        else:
            tl.store(
                q_out_ptr + position,
                q_out_offsets,
                token[:, None] < NUM_TOKENS,
            )
            tl.store(
                k_out_ptr + position,
                k_out_offsets,
                token[:, None] < NUM_TOKENS,
            )


@triton.jit
def _fused_qk_complex_rope_unpacked_tokens_kernel(
    q_ptr,
    k_ptr,
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr,
    k_out_ptr,
    METADATA: tl.constexpr,
):
    NUM_TOKENS: tl.constexpr = METADATA[0]
    NUM_HEADS: tl.constexpr = METADATA[1]
    HEAD_DIM: tl.constexpr = METADATA[2]
    BLOCK_TOKENS: tl.constexpr = METADATA[3]
    NUM_PROGRAMS: tl.constexpr = METADATA[4]
    USE_INT64: tl.constexpr = METADATA[5]
    index = tl.arange(0, NUM_HEADS * HEAD_DIM)
    dim_offsets = tl.arange(0, HEAD_DIM)
    program_id = tl.program_id(0)
    if USE_INT64:
        program_id = program_id.to(tl.int64)
    for block_index in range(
        program_id, tl.cdiv(NUM_TOKENS, BLOCK_TOKENS), NUM_PROGRAMS
    ):
        token = block_index * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        position = token[:, None] * NUM_HEADS * HEAD_DIM + index[None, :]
        freq_ptr = freqs_ptr + token[:, None] * HEAD_DIM + dim_offsets[None, :]
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            q_values = tl.load(q_ptr + position).to(tl.float32)
            k_values = tl.load(k_ptr + position).to(tl.float32)
            freq_values = tl.load(freq_ptr)
        else:
            q_values = tl.load(
                q_ptr + position, token[:, None] < NUM_TOKENS, 0
            ).to(tl.float32)
            k_values = tl.load(
                k_ptr + position, token[:, None] < NUM_TOKENS, 0
            ).to(tl.float32)
            freq_values = tl.load(freq_ptr, token[:, None] < NUM_TOKENS, 0)
        q_real, q_imag = tl.split(
            tl.reshape(q_values, (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2, 2))
        )
        k_real, k_imag = tl.split(
            tl.reshape(k_values, (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2, 2))
        )
        freq_real, freq_imag = tl.split(
            tl.reshape(freq_values, (BLOCK_TOKENS, HEAD_DIM // 2, 2))
        )
        freq_real = tl.reshape(
            tl.broadcast_to(
                freq_real[:, None, :], (BLOCK_TOKENS, NUM_HEADS, HEAD_DIM // 2)
            ),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2),
        )
        freq_imag = tl.reshape(
            tl.broadcast_to(
                freq_imag[:, None, :], (BLOCK_TOKENS, NUM_HEADS, HEAD_DIM // 2)
            ),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2),
        )
        q_out_real = q_real * freq_real - q_imag * freq_imag
        q_out_imag = q_imag * freq_real + q_real * freq_imag
        k_out_real = k_real * freq_real - k_imag * freq_imag
        k_out_imag = k_imag * freq_real + k_real * freq_imag
        q_out_offsets = tl.reshape(
            tl.join(q_out_real, q_out_imag),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM),
        )
        k_out_offsets = tl.reshape(
            tl.join(k_out_real, k_out_imag),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM),
        )
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            tl.store(q_out_ptr + position, q_out_offsets)
            tl.store(k_out_ptr + position, k_out_offsets)
        else:
            tl.store(
                q_out_ptr + position,
                q_out_offsets,
                token[:, None] < NUM_TOKENS,
            )
            tl.store(
                k_out_ptr + position,
                k_out_offsets,
                token[:, None] < NUM_TOKENS,
            )


@triton.jit
def _fused_qk_complex_rope_tokens_unpacked_bf16_kernel(
    q_ptr: tl.pointer_type(tl.bfloat16),
    k_ptr: tl.pointer_type(tl.bfloat16),
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr: tl.pointer_type(tl.bfloat16),
    k_out_ptr: tl.pointer_type(tl.bfloat16),
    METADATA: tl.constexpr,
):
    _fused_qk_complex_rope_unpacked_tokens_kernel(
        q_ptr, k_ptr, freqs_ptr, q_out_ptr, k_out_ptr, METADATA
    )


@triton.jit
def _fused_qk_complex_rope_stream_tokens(
    q_ptr: tl.pointer_type(tl.uint32),
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr: tl.pointer_type(tl.uint32),
    METADATA: tl.constexpr,
    group_program_id,
    GROUPS: tl.constexpr,
):
    NUM_TOKENS: tl.constexpr = METADATA[0]
    NUM_HEADS: tl.constexpr = METADATA[1]
    HEAD_DIM: tl.constexpr = METADATA[2]
    BLOCK_TOKENS: tl.constexpr = METADATA[3]
    USE_INT64: tl.constexpr = METADATA[5]
    index = tl.arange(0, NUM_HEADS * HEAD_DIM // 2)
    dim_offsets = tl.arange(0, HEAD_DIM)
    program_id = group_program_id
    if USE_INT64:
        program_id = program_id.to(tl.int64)
    NUM_BLOCKS: tl.constexpr = tl.cdiv(NUM_TOKENS, BLOCK_TOKENS)
    start = program_id * NUM_BLOCKS // GROUPS
    end = (program_id + 1) * NUM_BLOCKS // GROUPS
    for block_index in range(start, end):
        token = block_index * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        position = (
            token[:, None] * (NUM_HEADS * HEAD_DIM // 2) + index[None, :]
        )
        freq_ptr = freqs_ptr + token[:, None] * HEAD_DIM + dim_offsets[None, :]
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            freq_values = tl.load(freq_ptr)
        else:
            freq_values = tl.load(freq_ptr, token[:, None] < NUM_TOKENS, 0)
        freq_real, freq_imag = tl.split(
            tl.reshape(freq_values, (BLOCK_TOKENS, HEAD_DIM // 2, 2))
        )
        freq_real = tl.reshape(
            tl.broadcast_to(
                freq_real[:, None, :], (BLOCK_TOKENS, NUM_HEADS, HEAD_DIM // 2)
            ),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2),
        )
        freq_imag = tl.reshape(
            tl.broadcast_to(
                freq_imag[:, None, :], (BLOCK_TOKENS, NUM_HEADS, HEAD_DIM // 2)
            ),
            (BLOCK_TOKENS, NUM_HEADS * HEAD_DIM // 2),
        )
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            q_bits = tl.load(q_ptr + position)
        else:
            q_bits = tl.load(q_ptr + position, token[:, None] < NUM_TOKENS, 0)
        q_real = (q_bits << 16).to(tl.float32, bitcast=True)
        q_imag = (q_bits & 4294901760).to(tl.float32, bitcast=True)
        q_out_real = q_real * freq_real - q_imag * freq_imag
        q_out_imag = q_imag * freq_real + q_real * freq_imag
        q_out_offsets = (
            _fused_qk_complex_rope_to_bf16_bits(q_out_real)
            | q_out_imag.to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
            .to(tl.int32)
            << 16
        )
        if NUM_TOKENS % BLOCK_TOKENS == 0:
            tl.store(q_out_ptr + position, q_out_offsets)
        else:
            tl.store(
                q_out_ptr + position,
                q_out_offsets,
                token[:, None] < NUM_TOKENS,
            )


@triton.jit
def _fused_qk_complex_rope_sequential_tokens_kernel(
    q_ptr: tl.pointer_type(tl.uint32),
    k_ptr: tl.pointer_type(tl.uint32),
    freqs_ptr: tl.pointer_type(tl.float32),
    q_out_ptr: tl.pointer_type(tl.uint32),
    k_out_ptr: tl.pointer_type(tl.uint32),
    METADATA: tl.constexpr,
):
    NUM_PROGRAMS: tl.constexpr = METADATA[4]
    GROUPS: tl.constexpr = NUM_PROGRAMS // 2
    program_id = tl.program_id(0)
    if program_id < GROUPS:
        _fused_qk_complex_rope_stream_tokens(
            q_ptr, freqs_ptr, q_out_ptr, METADATA, program_id, GROUPS
        )
    else:
        _fused_qk_complex_rope_stream_tokens(
            k_ptr, freqs_ptr, k_out_ptr, METADATA, program_id - GROUPS, GROUPS
        )


@triton.jit
def _fused_qk_complex_rope_packed_tokens_inplace_kernel(
    q_ptr: tl.pointer_type(tl.uint32),
    k_ptr: tl.pointer_type(tl.uint32),
    freqs_ptr: tl.pointer_type(tl.float32),
    METADATA: tl.constexpr,
):
    _fused_qk_complex_rope_packed_tokens_kernel(
        q_ptr, k_ptr, freqs_ptr, q_ptr, k_ptr, METADATA
    )


def fused_qk_complex_rope(
    q,
    k,
    freqs_cis,
):
    num_elements = q.numel()
    if not num_elements:
        return (
            torch.empty(q.shape, dtype=q.dtype, device=q.device),
            torch.empty(k.shape, dtype=k.dtype, device=k.device),
        )
    num_heads, head_dim = q.shape[-2:]
    contiguous = (
        q.is_contiguous() and k.is_contiguous() and freqs_cis.is_contiguous()
    )
    if not contiguous:
        return _fused_qk_complex_rope_compute_strided(q, k, freqs_cis)
    num_tokens = num_elements // (num_heads * head_dim)
    if _fused_qk_complex_rope_is_even_fast_path(q, k, head_dim):
        # Even head dims stream whole tokens as contiguous word vectors. The
        # packed-token schedules stay ahead only on very large inputs.
        if num_tokens <= 8192 and num_heads * (head_dim // 2) <= 4096:
            inplace = True
            q_storage = q.untyped_storage().data_ptr()
            k_storage = k.untyped_storage().data_ptr()
            freq_storage = freqs_cis.untyped_storage().data_ptr()
            inplace = (
                q_storage != k_storage
                and q_storage != freq_storage
                and k_storage != freq_storage
            )
            if inplace:
                q_out, k_out = q, k
            else:
                q_out = torch.empty_like(q)
                k_out = torch.empty_like(k)
            return _fused_qk_complex_rope_launch_even(
                q, k, freqs_cis, q_out, k_out, num_tokens, num_heads, head_dim
            )
    if not (
        (num_heads & num_heads - 1 == 0)
        and (head_dim & head_dim - 1 == 0)
        and (num_heads * head_dim <= 2048)
    ):
        if (
            _fused_qk_complex_rope_is_even_fast_path(q, k, head_dim)
            and num_heads * (head_dim // 2) <= 4096
            and num_tokens * num_heads * (head_dim // 2) < 2**31
        ):
            return _fused_qk_complex_rope_launch_even(
                q,
                k,
                freqs_cis,
                torch.empty_like(q),
                torch.empty_like(k),
                num_tokens,
                num_heads,
                head_dim,
            )
        return _fused_qk_complex_rope_compute_strided(q, k, freqs_cis)
    block_tokens = min(8, max(1, 4096 // (num_heads * head_dim)))
    if num_tokens < block_tokens:
        block_tokens = 1 << num_tokens.bit_length() - 1
    packed = (
        q.dtype == torch.bfloat16
        and (num_elements >= 2097152 or block_tokens * head_dim > 512)
        and (q.storage_offset() % 2 == k.storage_offset() % 2 == 0)
    )
    if not packed and block_tokens * head_dim > 512:
        return _fused_qk_complex_rope_compute_strided(q, k, freqs_cis)
    use_seq = False
    if packed and num_elements >= 33554432:
        alt = min(4, 8192 // (num_heads * head_dim), 4096 // head_dim)
        if alt > block_tokens and num_tokens % alt == 0:
            block_tokens = alt
            use_seq = True
    num_programs = min((num_tokens + block_tokens - 1) // block_tokens, 32768)
    if use_seq:
        num_programs = min(num_programs, 40)
    inplace = q.is_contiguous() and k.is_contiguous()
    if inplace:
        q_strides = q.untyped_storage().data_ptr()
        k_strides = k.untyped_storage().data_ptr()
        freq_strides = freqs_cis.untyped_storage().data_ptr()
        inplace = (
            q_strides != k_strides
            and q_strides != freq_strides
            and k_strides != freq_strides
        )
    if inplace:
        q_out, k_out = q, k
    else:
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)
    freqs_real = freqs_cis.data_ptr()
    if packed and inplace and not use_seq:
        q_address = q.data_ptr()
        k_address = k.data_ptr()
        kernel = _fused_qk_complex_rope_packed_tokens_inplace_kernel
        kernel.run(
            q_address,
            k_address,
            freqs_real,
            (
                num_tokens,
                num_heads,
                head_dim,
                block_tokens,
                num_programs,
                num_elements + 4096 > 2147483647,
            ),
            grid=(num_programs,),
            warmup=False,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return (q_out, k_out)
    if packed:
        q_address = q.data_ptr()
        k_address = k.data_ptr()
        q_out_address = q_out.data_ptr()
        k_out_address = k_out.data_ptr()
        kernel = (
            _fused_qk_complex_rope_sequential_tokens_kernel
            if use_seq
            else _fused_qk_complex_rope_packed_tokens_kernel
        )
    else:
        if q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16:
            q_address, k_address, q_out_address, k_out_address = (
                q.data_ptr(),
                k.data_ptr(),
                q_out.data_ptr(),
                k_out.data_ptr(),
            )
            kernel = _fused_qk_complex_rope_tokens_unpacked_bf16_kernel
        else:
            q_address, k_address, q_out_address, k_out_address = (
                q,
                k,
                q_out,
                k_out,
            )
            kernel = _fused_qk_complex_rope_unpacked_tokens_kernel
    kernel.run(
        q_address,
        k_address,
        freqs_real,
        q_out_address,
        k_out_address,
        (
            num_tokens,
            num_heads,
            head_dim,
            block_tokens,
            num_programs,
            num_elements + 4096 > 2147483647,
        ),
        grid=(num_programs,),
        warmup=False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return (q_out, k_out)


__all__ = ["fused_qk_complex_rope"]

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

_MAX_GRID = 48
_MAX_TOKENS_PER_TILE = 16


def _pick_token_tile(num_tokens):
    tile = 1
    while tile * 2 <= _MAX_TOKENS_PER_TILE and num_tokens % (tile * 2) == 0:
        tile *= 2
    while tile > 1 and num_tokens // tile < 16:
        tile //= 2
    return tile


@triton.jit
def _fused_qk_complex_rope_rows_kernel(
    q_ptr,
    k_ptr,
    freqs_ptr,
    q_out_ptr,
    k_out_ptr,
    num_rows,
    SHAPE: tl.constexpr,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    FREQ_STRIDES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    FAST: tl.constexpr,
    HEADS: tl.constexpr,
    D2: tl.constexpr,
    K_TOK: tl.constexpr,
    NPROG: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    if FAST:
        pid = tl.program_id(0)
        block_pairs: tl.constexpr = K_TOK * HEADS * D2
        j = tl.arange(0, block_pairs).to(tl.uint32)
        kk = tl.arange(0, K_TOK)
        cc = tl.arange(0, D2)
        num_tiles = num_rows // K_TOK
        for tile in tl.range(pid, num_tiles, NPROG):
            tok = tile * K_TOK + kk
            p = tile * block_pairs + j
            fw = tl.cast(
                tl.load(freqs_ptr + tok[:, None] * D2 + cc[None, :]),
                tl.uint64,
                bitcast=True,
            )
            fr = tl.cast(
                (fw & 0xFFFFFFFF).to(tl.uint32), tl.float32, bitcast=True
            )
            fi = tl.cast((fw >> 32).to(tl.uint32), tl.float32, bitcast=True)
            fr_blk = tl.reshape(
                tl.broadcast_to(fr[:, None, :], (K_TOK, HEADS, D2)),
                (block_pairs,),
            )
            fi_blk = tl.reshape(
                tl.broadcast_to(fi[:, None, :], (K_TOK, HEADS, D2)),
                (block_pairs,),
            )
            wq = tl.cast(tl.load(q_ptr + p), tl.uint32, bitcast=True)
            wk = tl.cast(tl.load(k_ptr + p), tl.uint32, bitcast=True)
            if IS_BF16:
                qr = tl.cast(wq << 16, tl.float32, bitcast=True)
                qi = tl.cast(wq & 0xFFFF0000, tl.float32, bitcast=True)
                kr = tl.cast(wk << 16, tl.float32, bitcast=True)
                ki = tl.cast(wk & 0xFFFF0000, tl.float32, bitcast=True)
                q_out_r = (qr * fr_blk - qi * fi_blk).to(tl.bfloat16)
                q_out_i = (qi * fr_blk + qr * fi_blk).to(tl.bfloat16)
                k_out_r = (kr * fr_blk - ki * fi_blk).to(tl.bfloat16)
                k_out_i = (ki * fr_blk + kr * fi_blk).to(tl.bfloat16)
            else:
                qr = tl.cast(
                    (wq & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True
                ).to(tl.float32)
                qi = tl.cast(
                    (wq >> 16).to(tl.uint16), tl.float16, bitcast=True
                ).to(tl.float32)
                kr = tl.cast(
                    (wk & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True
                ).to(tl.float32)
                ki = tl.cast(
                    (wk >> 16).to(tl.uint16), tl.float16, bitcast=True
                ).to(tl.float32)
                q_out_r = (qr * fr_blk - qi * fi_blk).to(tl.float16)
                q_out_i = (qi * fr_blk + qr * fi_blk).to(tl.float16)
                k_out_r = (kr * fr_blk - ki * fi_blk).to(tl.float16)
                k_out_i = (ki * fr_blk + kr * fi_blk).to(tl.float16)
            q_low = tl.cast(q_out_r, tl.uint16, bitcast=True).to(tl.uint32)
            q_high = tl.cast(q_out_i, tl.uint16, bitcast=True).to(tl.uint32)
            tl.store(
                q_out_ptr + p,
                tl.cast((q_high << 16) | q_low, tl.int32, bitcast=True),
            )
            k_low = tl.cast(k_out_r, tl.uint16, bitcast=True).to(tl.uint32)
            k_high = tl.cast(k_out_i, tl.uint16, bitcast=True).to(tl.uint32)
            tl.store(
                k_out_ptr + p,
                tl.cast((k_high << 16) | k_low, tl.int32, bitcast=True),
            )
    else:
        pid = tl.program_id(0)
        num_programs = tl.num_programs(0)
        dim_offsets = tl.arange(0, BLOCK_DIM)
        for block_start in tl.range(
            pid * BLOCK_ROWS, num_rows, num_programs * BLOCK_ROWS
        ):
            row = block_start + tl.arange(0, BLOCK_ROWS)
            head_index = row % SHAPE[-2]
            token_index = row // SHAPE[-2]
            q_base = head_index * Q_STRIDES[-2]
            k_base = head_index * K_STRIDES[-2]
            freq_base = tl.full((BLOCK_ROWS,), 0, tl.int32)
            for axis in tl.static_range(len(SHAPE) - 3, -1, -1):
                coord = token_index % SHAPE[axis]
                token_index = token_index // SHAPE[axis]
                q_base += coord * Q_STRIDES[axis]
                k_base += coord * K_STRIDES[axis]
                freq_base += coord * FREQ_STRIDES[axis]
            mask = (row[:, None] < num_rows) & (
                dim_offsets[None, :] < SHAPE[-1]
            )
            q_values = tl.load(
                q_ptr + q_base[:, None] + dim_offsets[None, :] * Q_STRIDES[-1],
                mask,
                0,
            ).to(tl.float32)
            k_values = tl.load(
                k_ptr + k_base[:, None] + dim_offsets[None, :] * K_STRIDES[-1],
                mask,
                0,
            ).to(tl.float32)
            q_real, q_imag = tl.split(
                tl.reshape(q_values, (BLOCK_ROWS, BLOCK_DIM // 2, 2))
            )
            k_real, k_imag = tl.split(
                tl.reshape(k_values, (BLOCK_ROWS, BLOCK_DIM // 2, 2))
            )
            if SHAPE[-2] % BLOCK_ROWS == 0:
                freq_token = block_start // SHAPE[-2]
                freq_base_offset = 0
                for axis in tl.static_range(len(SHAPE) - 3, -1, -1):
                    coord = freq_token % SHAPE[axis]
                    freq_token = freq_token // SHAPE[axis]
                    freq_base_offset += coord * FREQ_STRIDES[axis]
                freq_values = tl.load(
                    freqs_ptr
                    + freq_base_offset
                    + (dim_offsets // 2) * FREQ_STRIDES[-2]
                    + (dim_offsets % 2) * FREQ_STRIDES[-1],
                    dim_offsets < SHAPE[-1],
                    0,
                )
                freq_real, freq_imag = tl.split(
                    tl.reshape(freq_values, (BLOCK_DIM // 2, 2))
                )
                q_out_real = (
                    q_real * freq_real[None, :] - q_imag * freq_imag[None, :]
                )
                q_out_imag = (
                    q_imag * freq_real[None, :] + q_real * freq_imag[None, :]
                )
                k_out_real = (
                    k_real * freq_real[None, :] - k_imag * freq_imag[None, :]
                )
                k_out_imag = (
                    k_imag * freq_real[None, :] + k_real * freq_imag[None, :]
                )
            else:
                freq_values = tl.load(
                    freqs_ptr
                    + freq_base[:, None]
                    + (dim_offsets[None, :] // 2) * FREQ_STRIDES[-2]
                    + (dim_offsets[None, :] % 2) * FREQ_STRIDES[-1],
                    mask,
                    0,
                )
                freq_real, freq_imag = tl.split(
                    tl.reshape(freq_values, (BLOCK_ROWS, BLOCK_DIM // 2, 2))
                )
                q_out_real = q_real * freq_real - q_imag * freq_imag
                q_out_imag = q_imag * freq_real + q_real * freq_imag
                k_out_real = k_real * freq_real - k_imag * freq_imag
                k_out_imag = k_imag * freq_real + k_real * freq_imag
            q_out_values = tl.reshape(
                tl.join(q_out_real, q_out_imag), (BLOCK_ROWS, BLOCK_DIM)
            )
            k_out_values = tl.reshape(
                tl.join(k_out_real, k_out_imag), (BLOCK_ROWS, BLOCK_DIM)
            )
            tl.store(
                q_out_ptr + row[:, None] * SHAPE[-1] + dim_offsets[None, :],
                q_out_values,
                mask,
            )
            tl.store(
                k_out_ptr + row[:, None] * SHAPE[-1] + dim_offsets[None, :],
                k_out_values,
                mask,
            )


def fused_qk_complex_rope(
    q,
    k,
    freqs_cis,
):
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    if q.numel() == 0:
        return q_out, k_out
    freqs_real = torch.view_as_real(freqs_cis)
    head_dim = q.shape[-1] if q.ndim >= 1 else 0
    heads = q.shape[-2] if q.ndim >= 2 else 0
    half_dim = head_dim // 2
    fast = (
        q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype
        and q.ndim == 3
        and q.shape == k.shape
        and heads > 0
        and (heads & (heads - 1)) == 0
        and half_dim > 0
        and (half_dim & (half_dim - 1)) == 0
        and q.is_contiguous()
        and k.is_contiguous()
        and freqs_cis.dtype == torch.complex64
        and freqs_cis.ndim == 2
        and freqs_cis.is_contiguous()
        and freqs_cis.shape == (q.shape[0], half_dim)
    )
    if fast:
        num_tokens = q.shape[0]
        token_tile = _pick_token_tile(num_tokens)
        grid = min(_MAX_GRID, num_tokens // token_tile)
        _fused_qk_complex_rope_rows_kernel[(grid,)](
            q.view(torch.int32),
            k.view(torch.int32),
            freqs_cis.view(torch.int64),
            q_out.view(torch.int32),
            k_out.view(torch.int32),
            num_tokens,
            (1, 1, 1),
            (0, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            1,
            1,
            True,
            heads,
            half_dim,
            token_tile,
            grid,
            q.dtype == torch.bfloat16,
            num_warps=1,
        )
        return q_out, k_out
    num_rows = q.numel() // q.shape[-1]
    block_rows = 8
    grid = min(_MAX_GRID, triton.cdiv(num_rows, block_rows))
    _fused_qk_complex_rope_rows_kernel[(grid,)](
        q,
        k,
        freqs_real,
        q_out,
        k_out,
        num_rows,
        tuple(q.shape),
        q.stride(),
        k.stride(),
        freqs_real.stride(),
        block_rows,
        triton.next_power_of_2(q.shape[-1]),
        False,
        1,
        1,
        1,
        1,
        False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q_out, k_out


__all__ = ["fused_qk_complex_rope"]

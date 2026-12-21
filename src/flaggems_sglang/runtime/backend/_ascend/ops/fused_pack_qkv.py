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

"""Gather rows of contiguous q/k/v into one packed [3, N, H, D] slab.

Contiguous batch/token and head/dim offsets avoid quotient/remainder
arithmetic.

Two kernels:
  * ``_pack_rows``  -- fast path. Contiguous 16-bit q/k/v and a dense index
    tensor: one program covers ``BM`` output tokens by ``BN`` columns
    (``BM * BN`` elements per tensor), so a launch moves tens of KB per tensor
    instead of a single 4 KB row tile.  The destination is contiguous and the
    source is one contiguous ``BN``-wide run per token, which keeps both sides
    vectorised while cutting the program count by ``BM``.
  * ``_pack``       -- general fallback for strided inputs, other dtypes, or
    sizes whose element offsets no longer fit in 32-bit arithmetic.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _offset(
    token, column, S: tl.constexpr, D: tl.constexpr, STRIDES: tl.constexpr
):
    if STRIDES[0] == S * STRIDES[1] and STRIDES[2] == D * STRIDES[3]:
        return token * STRIDES[1] + column * STRIDES[3]
    return (
        (token // S) * STRIDES[0]
        + (token % S) * STRIDES[1]
        + (column // D) * STRIDES[2]
        + (column % D) * STRIDES[3]
    )


@triton.jit
def _pack_rows(
    Q,
    K,
    V,
    Index,
    Out,
    DT,
    NR,
    TOKENS,
    HD: tl.constexpr,
    IS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    tiles = HD // BN
    pid = tl.program_id(0)
    rows = (pid // tiles) * BM + tl.arange(0, BM)
    column = (pid % tiles) * BN + tl.arange(0, BN)
    mask = (rows < NR)[:, None]
    token = tl.load(Index + rows * IS, rows < NR, other=0)
    token = tl.where(token < 0, token + TOKENS, token)
    src = token[:, None] * HD + column[None, :]
    dst = rows[:, None] * HD + column[None, :]
    q = tl.load(Q + src, mask, other=0)
    tl.store(Out + dst, q, mask)
    k = tl.load(K + src, mask, other=0)
    tl.store(Out + DT + dst, k, mask)
    v = tl.load(V + src, mask, other=0)
    tl.store(Out + 2 * DT + dst, v, mask)


@triton.jit
def _pack(
    Q,
    K,
    V,
    Index,
    Out,
    N: tl.constexpr,
    TOKENS: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    IS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tiles = tl.cdiv(H * D, BLOCK)
    pid = tl.program_id(0).to(tl.int64)
    row = pid // tiles
    column = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    i = row * (H * D) + column
    valid = (column < H * D) & (i < N)
    token = tl.load(Index + row * IS).to(tl.int64)
    token = tl.where(token < 0, token + TOKENS, token)
    q = tl.load(Q + _offset(token, column, S, D, QS), valid, other=0)
    k = tl.load(K + _offset(token, column, S, D, KS), valid, other=0)
    v = tl.load(V + _offset(token, column, S, D, VS), valid, other=0)
    tl.store(Out + i, q, valid)
    tl.store(Out + N + i, k, valid)
    tl.store(Out + 2 * N + i, v, valid)


def _block_cols(hd):
    """Largest power-of-two column tile <= 2048 that divides ``hd``."""
    width = 1 << (min(2048, hd).bit_length() - 1)
    while width > 1 and hd % width:
        width //= 2
    return width


def _block_rows(rows, width):
    """Tokens per program.

    Targets ~64K elements per tensor per program (~128 KB of bf16 traffic),
    which is where a launch stops being bound by per-program overhead, while
    keeping the grid a few hundred programs wide so small token counts still
    spread over the cores. Narrow rows get proportionally more tokens to
    reach the same volume.
    """
    if rows >= 2048:
        block = 32
    elif rows >= 128:
        block = 16
    else:
        block = 8
    return max(1, min(block * (2048 // width), 65536 // width))


def _fast_path(q, k, v, indices, n):
    hd = q.shape[2] * q.shape[3]
    strides = (q.shape[0] * q.shape[1] * hd, hd, q.shape[3], 1)
    # The row kernel indexes with 32-bit arithmetic, so every element offset
    # (packed destination as well as the source) must stay in range.
    limit = 2**31
    return (
        q.dtype in (torch.bfloat16, torch.float16)
        and q.stride() == strides
        and k.stride() == strides
        and v.stride() == strides
        and indices.stride(0) == 1
        and max(3 * n, q.shape[0] * q.shape[1] * hd) < limit
        and _block_cols(hd) >= 64
    )


def fused_pack_qkv(q, k, v, indices):
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k, v must have the same [B,S,H,D] shape")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k, v must have the same dtype")
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must be a one-dimensional int32/int64 tensor")
    if any(t.device != q.device for t in (k, v, indices)):
        raise ValueError("all inputs must be on the same device")
    shape = (indices.numel(), q.shape[2], q.shape[3])
    storage = torch.empty((3, *shape), dtype=q.dtype, device=q.device)
    outputs = storage.unbind(0)
    rows = indices.numel()
    n = rows * q.shape[2] * q.shape[3]
    if n:
        if _fast_path(q, k, v, indices, n):
            hd = q.shape[2] * q.shape[3]
            width = _block_cols(hd)
            block_rows = _block_rows(rows, width)
            # Every token must be covered: rows past ``NR`` are masked off,
            # and the grid rounds the token count up to whole blocks.
            _pack_rows[(triton.cdiv(rows, block_rows) * (hd // width),)](
                q,
                k,
                v,
                indices,
                storage,
                n,
                rows,
                q.shape[0] * q.shape[1],
                hd,
                indices.stride(0),
                block_rows,
                width,
                num_warps=2,
            )
        else:
            block = min(
                8192,
                max(256, triton.next_power_of_2(q.shape[2] * q.shape[3])),
            )
            column_tiles = triton.cdiv(q.shape[2] * q.shape[3], block)
            _pack[(indices.numel() * column_tiles,)](
                q,
                k,
                v,
                indices,
                storage,
                n,
                q.shape[0] * q.shape[1],
                q.shape[1],
                q.shape[2],
                q.shape[3],
                q.stride(),
                k.stride(),
                v.stride(),
                indices.stride(0),
                block,
            )
    return outputs


__all__ = ["fused_pack_qkv"]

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

"""Hygon sequence-length expansion: Triton v0 and TLE-Raw HIP v1."""

import operator
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

_ROWS, _TOKENS = 16, 32
_V1_ROWS, _V1_TARGET_BLOCKS = 256, 160
_INT_MAX = 2**31 - 1
_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )


@triton.jit(
    do_not_specialize=("N", "capacity"),
    do_not_specialize_on_alignment=("qo", "kv"),
)
def _seqlens_expand_triton_v0(
    qo,
    kv,
    out,
    N,
    capacity: tl.int64,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS
    rows = row0 + tl.arange(0, ROWS)
    lengths = tl.load(qo + rows, mask=rows < N, other=0)
    tile_start = tl.program_id(1) * TOKENS
    if tile_start > 0 and tl.max(lengths, axis=0) <= tile_start:
        return
    ends = tl.load(kv + rows, mask=rows < N, other=0)

    partial = tl.full((256,), 0, tl.int64)
    for start in range(0, row0, 256):
        indices = start + tl.arange(0, 256)
        partial += tl.load(qo + indices, mask=indices < row0, other=0)
    carry = tl.sum(partial, axis=0)

    # Compute exclusive offsets for the 16-request tile.
    row_offsets = tl.cumsum(lengths.to(tl.int64), axis=0) - lengths

    slots = tl.arange(0, ROWS * TOKENS)
    row = slots // TOKENS
    token = tile_start + slots % TOKENS
    limit = tl.gather(lengths, row, axis=0)
    start = carry + tl.gather(row_offsets, row, axis=0)

    # Clamp KV first to avoid int32 underflow for negative KV lengths.
    base = tl.gather(tl.maximum(ends, 0) - lengths, row, axis=0)

    dst = start + token
    valid = (token < limit) & (dst.to(tl.uint64) < capacity)
    tl.store(out + dst, tl.maximum(base + token + 1, 0), mask=valid)


if _VERSION == "v1":
    try:
        from triton._flagtree_backend import FLAGTREE_BACKEND
        from triton.experimental.tle.language import raw
        from triton.experimental.tle.raw import dialect
    except ImportError as exc:
        raise ImportError(
            "seqlens_expand_triton v1 requires FlagTree HCU TLE-Raw"
        ) from exc
    if FLAGTREE_BACKEND != "hcu":
        raise RuntimeError("seqlens_expand_triton v1 requires the HCU backend")

    @dialect(
        name="hcu",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="expand_tile",
    )
    def tile_raw(*args, **kwargs): ...

    @triton.jit(
        do_not_specialize=("N", "capacity", "tile_len"),
        do_not_specialize_on_alignment=("qo", "kv"),
    )
    def _seqlens_expand_triton_v1(
        qo,
        kv,
        out,
        N,
        capacity: tl.int64,
        tile_len: tl.int64,
        ROWS: tl.constexpr,
    ):
        tl.static_assert(ROWS == 256, "fixed 256-row block mapping")
        row0 = tl.program_id(0) * ROWS
        tile_start = tl.program_id(1).to(tl.int64) * tile_len
        raw.call(
            tile_raw, [qo, kv, out, row0, N, tile_start, tile_len, capacity]
        )


def seqlens_expand_triton(extend_seq_lens, seq_lens, total_len, max_q_len):
    """Expand nonnegative query lengths; total_len is their sum."""
    if extend_seq_lens.device != seq_lens.device:
        raise ValueError("inputs must be on the same device")
    if extend_seq_lens.device.type != "cuda":
        raise ValueError("seqlens_expand_triton requires GPU inputs")
    if extend_seq_lens.dtype != torch.int32 or seq_lens.dtype != torch.int32:
        raise TypeError("extend_seq_lens and seq_lens must both be int32")
    if extend_seq_lens.ndim != 1 or extend_seq_lens.shape != seq_lens.shape:
        raise ValueError("inputs must be 1D vectors of equal length")

    capacity, max_q = operator.index(total_len), operator.index(max_q_len)
    n = extend_seq_lens.numel()
    if capacity < 0 or max_q < 0:
        raise ValueError("capacity and max_q_len must be nonnegative")
    if n > _INT_MAX:
        raise ValueError("batch size exceeds the int32 row index range")

    out = torch.empty(capacity, dtype=torch.int32, device=seq_lens.device)
    if n == 0 or capacity == 0 or max_q == 0:
        return out
    qo, kv = extend_seq_lens.contiguous(), seq_lens.contiguous()
    if _VERSION == "v0":
        useful = min(max_q, capacity, _INT_MAX)
        grid = (triton.cdiv(n, _ROWS), triton.cdiv(useful, _TOKENS))
        _seqlens_expand_triton_v0[grid](
            qo, kv, out, n, capacity, _ROWS, _TOKENS, num_warps=1
        )
    else:
        # Partition 256-row groups into 256-aligned tiles (~160 blocks).
        ng = (n + 255) >> 8
        max_gtok = min((n if n < 256 else 256) * max_q, capacity)
        nt_want = _V1_TARGET_BLOCKS // ng or 1
        tile_len = (((max_gtok + nt_want - 1) // nt_want + 255) >> 8) << 8
        grid = (ng, (max_gtok + tile_len - 1) // tile_len)
        _seqlens_expand_triton_v1[grid](
            qo, kv, out, n, capacity, tile_len, _V1_ROWS, num_warps=4
        )
    return out


__all__ = ["seqlens_expand_triton"]

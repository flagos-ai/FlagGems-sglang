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

"""Ascend candidate for kvcache/concat_and_cast_mha_k.

Copy ``k_nope`` next to a broadcast of the per-token ``k_rope`` row into a
fresh ``(tokens, heads, nope_dim + rope_dim)`` tensor.

The kernel writes every output row with a *single contiguous store*.  On this
device a store that emits 256 B of a 384 B row (or 128 B of it, for the RoPE
half) sustains only ~1.1 TB/s, because each partial row forces a
read-modify-write of the surrounding cache lines; a full-row store reaches
~3.3 TB/s.  So the tile is built as ``(tokens, heads, groups, lanes)`` where
``lanes == rope_dim`` and the row splits into ``groups`` whole lane-chunks:
the first ``nope_dim // lanes`` chunks come from ``k_nope`` and the last one
from the broadcast ``k_rope``.  Both loads and the store keep the innermost
``lanes`` axis contiguous, so the compiler vectorises all three.

The group axis is selected with ``tl.where`` on a constexpr index range and
the ``k_nope`` read masks that axis instead of the lane axis.  Masking (or
wrapping) the *lane* axis, or indexing with a tensor ``//``/``%``, drops the
lowering into a per-element fallback that is 50-300x slower here.

Programs are persistent: ``grid = min(token_blocks, 48)`` (one per vector
core) each looping over token blocks, because every extra program costs
~11 ns of launch time -- thousands of tiny programs cost more than the copy
itself.  The token block is capped so the tile stays well inside the vector
core's UB budget (see ``_TILE_BYTES``); a tile that overflows fails to
compile at all.

Shapes that do not split into whole ``rope_dim`` lane-chunks (odd dims, odd
head counts, strided inputs) take a bounded generic kernel over flat
``(token, head)`` rows, which keeps the same single-store property.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _concat_cast_block(
    NOPE,
    ROPE,
    OUT,
    H: tl.constexpr,
    NG: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    RT: tl.constexpr,
    NT: tl.constexpr,
    PROG: tl.constexpr,
):
    """Persistent grid; one ``(RT, H, G, L)`` output tile per token block."""
    for w in range(tl.program_id(0), NT, PROG):
        toks = w * RT + tl.arange(0, RT)
        lanes = tl.arange(0, L)
        grp = tl.arange(0, G)
        # (RT, H, 1) flattened row id, expanded to the (RT, H, G, L) tile.
        rows = toks[:, None, None] * H + tl.arange(0, H)[None, :, None]
        base = rows[:, :, :, None]
        vals = tl.load(
            NOPE
            + base * (NG * L)
            + grp[None, None, :, None] * L
            + lanes[None, None, None, :],
            mask=(grp < NG)[None, None, :, None],
            other=0,
        )
        rope = tl.load(ROPE + toks[:, None] * ((G - NG) * L) + lanes[None, :])
        vals = tl.where(
            (grp < NG)[None, None, :, None], vals, rope[:, None, None, :]
        )
        tl.store(
            OUT
            + base * D
            + grp[None, None, :, None] * L
            + lanes[None, None, None, :],
            vals,
        )


@triton.jit
def _concat_cast_generic(
    NOPE,
    ROPE,
    OUT,
    T,
    H: tl.constexpr,
    DN: tl.constexpr,
    DR: tl.constexpr,
    NS0: tl.constexpr,
    NS1: tl.constexpr,
    NS2: tl.constexpr,
    RS0: tl.constexpr,
    RS2: tl.constexpr,
    BW: tl.constexpr,
    ROWS: tl.constexpr,
    NROWS: tl.constexpr,
    PROG: tl.constexpr,
):
    """Fallback for odd dims/strides: bounded (ROWS, BW) row tiles, one store.

    ``BW`` is the padded row width, so the column axis needs its own bound:
    without it the padding lanes would write into the following rows.
    """
    cols = tl.arange(0, BW)
    has_rope = cols >= DN
    in_row = cols < DN + DR
    nope_mask = (~has_rope) & in_row
    rope_mask = has_rope & in_row
    for w in range(tl.program_id(0), NROWS, PROG):
        rows = w * ROWS + tl.arange(0, ROWS)
        rm = rows < NROWS
        tok = rows // H
        head = rows % H
        vals = tl.load(
            NOPE
            + tok[:, None] * NS0
            + head[:, None] * NS1
            + cols[None, :] * NS2,
            mask=rm[:, None] & nope_mask[None, :],
            other=0,
        )
        rope = tl.load(
            ROPE + tok[:, None] * RS0 + (cols[None, :] - DN) * RS2,
            mask=rm[:, None] & rope_mask[None, :],
            other=0,
        )
        tl.store(
            OUT + rows[:, None] * (DN + DR) + cols[None, :],
            tl.where(has_rope[None, :], rope, vals),
            mask=rm[:, None] & in_row[None, :],
        )


# One persistent program per vector core; extra programs only add launch cost.
_PROGRAMS = 48
# Per-program output-tile budget, in bytes (49152 = 2 rows * H * 192 lanes for
# H=32).  The vector core's UB is only 1_572_864 bits = 192 KiB and the
# lowered tile keeps the loaded values, the broadcast RoPE and the merged
# result live simultaneously, so the output tile must stay near a quarter of
# it.  Measured: (4 tokens, 32 heads, 3 groups, 64 lanes) = 48 KiB compiles;
# 8 tokens (96 KiB) overflows, as does a single (128 heads, 192) row block
# until the tile shrinks back under the budget.
_TILE_BYTES = 49152
# Aim for at least this many token blocks so a wide device stays busy.
_MIN_BLOCKS = 8


def _block_tokens(tokens, heads, lanes, groups, itemsize):
    """Largest power-of-two token count per tile that fits the UB budget.

    Falls back to one token when a single row does not fit; that always
    lowers (it is what the H=128 correctness cases compile to).
    """
    elems_per_row = heads * groups * lanes
    budget = max(1, _TILE_BYTES // itemsize)
    block = 1
    while (
        block * 2 <= tokens
        and tokens % (block * 2) == 0
        and block * 2 * elems_per_row <= budget
    ):
        block *= 2
    # Parallelism beats tile size: keep at least _MIN_BLOCKS token blocks.
    while block > 1 and tokens // block < _MIN_BLOCKS:
        block >>= 1
    return block


def _is_pow2(value):
    return value > 0 and not value & (value - 1)


def concat_and_cast_mha_k(k, k_nope, k_rope):
    tokens, heads, nope_dim = k_nope.shape
    rope_dim = k_rope.shape[-1]
    out = torch.empty(
        (tokens, heads, nope_dim + rope_dim), dtype=k.dtype, device=k.device
    )
    if tokens == 0 or heads == 0 or nope_dim + rope_dim == 0:
        return out
    if (
        _is_pow2(heads)
        and _is_pow2(rope_dim)
        and nope_dim % rope_dim == 0
        and k_nope.stride() == (heads * nope_dim, nope_dim, 1)
        and k_rope.stride() == (rope_dim, rope_dim, 1)
        and k_nope.is_contiguous()
        and k_rope.is_contiguous()
    ):
        # Fused-row path: whole output rows, one contiguous store each.
        lanes = rope_dim
        nope_groups = nope_dim // rope_dim
        groups = nope_groups + 1
        block = _block_tokens(tokens, heads, lanes, groups, k.element_size())
        blocks = tokens // block
        grid = min(blocks, _PROGRAMS)
        _concat_cast_block[(grid,)](
            k_nope,
            k_rope.view(tokens, rope_dim),
            out,
            heads,
            nope_groups,
            groups,
            lanes,
            nope_dim + rope_dim,
            block,
            blocks,
            grid,
            num_warps=1,
        )
        return out
    # Fallback: generic bounded row tiles, one masked store.
    total = tokens * heads
    width = triton.next_power_of_2(nope_dim + rope_dim)
    # Strided sources make the compiler materialise a wider gather tile, so
    # shrink the row count (keeping each tile's element count bounded).
    rows = max(1, min(64, 4096 // max(1, width)))
    if k_nope.stride(2) != 1 or k_rope.stride(2) != 1:
        rows = max(1, rows // 4)
    grid = min(triton.cdiv(total, rows), _PROGRAMS)
    _concat_cast_generic[(grid,)](
        k_nope,
        k_rope,
        out,
        tokens,
        heads,
        nope_dim,
        rope_dim,
        k_nope.stride(0),
        k_nope.stride(1),
        k_nope.stride(2),
        k_rope.stride(0),
        k_rope.stride(2),
        width,
        rows,
        total,
        grid,
        num_warps=1,
    )
    return out


__all__ = ["concat_and_cast_mha_k"]

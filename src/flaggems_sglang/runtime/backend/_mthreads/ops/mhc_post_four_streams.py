# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

__all__ = ["mhc_post_four_streams"]


# S5000 schedules measured for BF16 residuals of width 4096. The tuple is
# (representative rows, row tile, column tile, persistent grid, warps).
_RECIPES = (
    (256, 1, 1024, 480, 8),
    (512, 2, 512, 480, 8),
    (768, 2, 512, 0, 4),
    (1024, 1, 1024, 0, 4),
    (1536, 2, 512, 0, 4),
    (2048, 1, 1024, 0, 4),
    (3072, 2, 512, 0, 4),
    (4096, 1, 1024, 480, 8),
    (8192, 2, 512, 0, 4),
    (16384, 2, 512, 0, 4),
    (32768, 1, 1024, 0, 4),
    (65536, 2, 512, 0, 4),
    (98304, 1, 1024, 0, 4),
    (131072, 2, 512, 0, 4),
)


@triton.jit
def _mix_four_streams(
    x,
    residual,
    post,
    comb,
    output,
    rows,
    hidden: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    COLS_PER_TILE: tl.constexpr,
    GRID: tl.constexpr,
):
    tile = tl.program_id(0)
    column_tiles = tl.cdiv(hidden, COLS_PER_TILE)
    end = tl.cdiv(rows, ROWS_PER_TILE) * column_tiles
    step = GRID if GRID else tl.num_programs(0)
    while tile < end:
        row = (tile // column_tiles) * ROWS_PER_TILE + tl.arange(
            0, ROWS_PER_TILE
        )
        col = (tile % column_tiles) * COLS_PER_TILE + tl.arange(
            0, COLS_PER_TILE
        )
        mask = (row[:, None] < rows) & (col[None, :] < hidden)
        base = row[:, None] * 4 * hidden + col[None, :]
        r0 = tl.load(residual + base, mask, 0).to(tl.float32)
        r1 = tl.load(residual + base + hidden, mask, 0).to(tl.float32)
        r2 = tl.load(residual + base + 2 * hidden, mask, 0).to(tl.float32)
        r3 = tl.load(residual + base + 3 * hidden, mask, 0).to(tl.float32)
        value = tl.load(x + row[:, None] * hidden + col[None, :], mask, 0).to(
            tl.float32
        )
        for stream in tl.static_range(4):
            coeff = comb + row * 16 + stream
            live = row < rows
            c0 = tl.load(coeff, live, 0)[:, None]
            c1 = tl.load(coeff + 4, live, 0)[:, None]
            c2 = tl.load(coeff + 8, live, 0)[:, None]
            c3 = tl.load(coeff + 12, live, 0)[:, None]
            p = tl.load(post + row * 4 + stream, live, 0)[:, None]
            mixed = ((r0 * c0 + r1 * c1) + r2 * c2) + r3 * c3
            tl.store(output + base + stream * hidden, p * value + mixed, mask)
        tile += step


def mhc_post_four_streams(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Mix four BF16 residual streams with row-local FP32 coefficients."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] == 0:
        raise ValueError("mHC expects a BF16 input with shape [rows, hidden]")
    rows, hidden = x.shape
    if (
        residual.shape != (rows, 4, hidden)
        or residual.dtype != x.dtype
        or post.shape not in ((rows, 4), (rows, 4, 1))
        or comb.shape != (rows, 4, 4)
        or post.dtype != torch.float32
        or comb.dtype != torch.float32
        or any(
            t.device != x.device or not t.is_contiguous()
            for t in (x, residual, post, comb)
        )
        or residual.numel() > 2**31
    ):
        raise ValueError("Unsupported mHC stream layout")
    output = torch.empty_like(residual)
    if not rows:
        return output
    _, row_tile, column_tile, persistent, warps = min(
        _RECIPES, key=lambda recipe: abs(recipe[0] - rows)
    )
    grid = persistent or triton.cdiv(rows, row_tile) * triton.cdiv(
        x.shape[1], column_tile
    )
    _mix_four_streams[(grid,)](
        x,
        residual,
        post,
        comb,
        output,
        rows,
        x.shape[1],
        row_tile,
        column_tile,
        persistent,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return output

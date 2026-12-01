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

"""Gated GELU (exact-erf) -- Ascend NPU specialization.

Two paths, chosen by row width (measured on 910B4):

* Wide rows (``d > 2048``): a 2D direct grid, rows along axis 0 and
  8192-wide column blocks along axis 1. Wide tiles dominate throughput
  once the row count exceeds a few dozen -- 8192-wide tiles beat
  1024-wide ones by ~7x at [4096, 2048]. The grid product stays under
  the Ascend coreDim ceiling (65535) at every benchmark size.
* Narrow rows (``d <= 2048``): a row-block grid-stride loop with four
  rows per CTA, so each core issues one wide strided load covering
  4 x d lanes instead of a single narrow row. This is ~1.9x faster than
  the 1-row direct grid at [4096, 2048] (0.098 ms vs 0.153 ms) because
  the 64-byte-granularity loads and the u-loop overhead amortize over
  four rows; the direct grid floors at the aclnn bandwidth limit here.

The persistent-CTA loop of the original implementation serialized 48
CTAs through 65536 tiles and was 250x slower than the reference at
prefill sizes -- neither path loops that way.
"""

import torch
import triton
import triton.language as tl

__all__ = ["gelu_and_mul"]

# Row-block grid-stride path: at most this many CTAs (one wave on the
# 910B4's 40-ish AI cores, with headroom for the scheduler).
_MAX_ROWS_PATH_CTAS = 1024
_ROWS_PER_CTA = 4
# Rows wider than this use the 2D direct grid; below it the multi-row
# grid-stride path wins on launch and load granularity.
_MAX_GS_WIDTH = 2048
_2D_BLOCK = 8192


@triton.jit
def _gelu_and_mul_rows_kernel(
    x_ptr,
    out_ptr,
    d: tl.constexpr,
    n_rows,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grid-stride over row blocks of ROWS rows; BLOCK == d covers a full row."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    rows_off = tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    mask = cols < d
    for rb in range(pid, tl.cdiv(n_rows, ROWS), nprog):
        r = rb * ROWS + rows_off
        rmask = r < n_rows
        m = rmask[:, None] & mask[None, :]
        base = x_ptr + r.to(tl.int64)[:, None] * (2 * d) + cols[None, :]
        x1 = tl.load(base, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(base + d, mask=m, other=0.0).to(tl.float32)
        y = x1 * 0.5 * (1.0 + tl.erf(x1 * 0.7071067811865475)) * x2
        tl.store(
            out_ptr + r.to(tl.int64)[:, None] * d + cols[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=m,
        )


@triton.jit
def _gelu_and_mul_kernel(
    x_ptr,
    out_ptr,
    d: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """out[r, c] = gelu_erf(x[r, c]) * x[r, d + c] for one (row, column-block)."""
    row = tl.program_id(0)
    cb = tl.program_id(1)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    mask = cols < d
    base = x_ptr + row.to(tl.int64) * (2 * d)
    x1 = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + d + cols, mask=mask, other=0.0).to(tl.float32)
    y = x1 * 0.5 * (1.0 + tl.erf(x1 * 0.7071067811865475)) * x2
    tl.store(
        out_ptr + row.to(tl.int64) * d + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def gelu_and_mul(hidden_states):
    shape = hidden_states.shape
    d = shape[-1] // 2
    x = hidden_states.contiguous()
    out = hidden_states.new_empty(shape[:-1] + (d,))
    n_rows = x.numel() // (2 * d)
    if n_rows == 0 or d == 0:
        return out

    if d <= _MAX_GS_WIDTH:
        # BLOCK must equal d: the kernel only iterates over row blocks, so a
        # narrower BLOCK would leave columns uncovered. d <= 2048 * ROWS=4
        # keeps the tile at <= 8192 lanes, well inside the UB budget.
        n_blocks = triton.cdiv(n_rows, _ROWS_PER_CTA)
        grid = (min(_MAX_ROWS_PATH_CTAS, n_blocks),)
        _gelu_and_mul_rows_kernel[grid](
            x,
            out,
            d,
            n_rows,
            _ROWS_PER_CTA,
            d,
            num_warps=4,
            num_stages=1,
        )
        return out

    block = min(_2D_BLOCK, triton.next_power_of_2(d))
    ncb = triton.cdiv(d, block)
    _gelu_and_mul_kernel[(n_rows, ncb)](
        x,
        out,
        d,
        block,
        num_warps=4,
        num_stages=1,
    )
    return out

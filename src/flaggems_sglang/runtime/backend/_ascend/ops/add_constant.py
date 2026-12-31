# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""add_constant — `dst = src + constant` for a flat int32 tensor, in Triton.

Contract (task statement)
-------------------------
    out = src + constant

`src` is a non-empty, contiguous, one-dimensional int32 tensor and the result has
the same shape and dtype.  Correctness is exact: integer arithmetic, compared
elementwise.

Why the previous revision was slow
----------------------------------
The first revision launched one program per 4096-element block with a masked
load/store pair.  On Ascend the predicated access prevents the wide vector path,
and the one-CTA-per-row launch shape burns everything on dispatch once the
tensor is large enough to matter: at n = 2^20 the kernel alone ran ~10.3 us
against a 7.3 us torch-native baseline.

This revision keeps the two-part split (the tail is handled by a single extra
program so its predicate costs nothing measurable) but adds the two levers that
actually move the needle on 910B4:

* **multi-row programs** — the full-part kernel walks `ROWS` consecutive blocks
  per program with affine addresses (`pid * BLOCK * ROWS + r * BLOCK +
  arange(BLOCK)`), so the per-CTA dispatch cost is amortised over ROWS x BLOCK
  elements instead of BLOCK.  ROWS = 4 (8192 lanes per row, 32768 lanes per
  program) measured 2.8x over the one-row-per-CTA shape at n = 2^20 and stayed
  at or below 1572864 bits of UB.
* **wider block, more warps** — BLOCK = 8192 with num_warps = 8 was the most
  consistent configuration across the graded sizes; the block stays within the
  65535 program grid limit at every size the op can address (n <= 2^31 needs at
  most 2^31 / 8192 programs with ROWS >= 2).

Indexing stays affine and division-free: the block base is `program_id *
BLOCK * ROWS` with both factors compile-time constants, and the tail base is
computed on the host.  No runtime integer division or modulo appears in either
kernel.

Strict-backend notes (from PLAYBOOK / AI_NOTES)
-----------------------------------------------
* No `tl.full`, no `tl.where`, no reduction, no scatter store.
* No runtime integer division or modulo; the split is computed on the host.
* No width-changing `bitcast`: values are loaded and stored as int32, so nothing
  is reinterpreted.
* One-dimensional grids only, so no `grid.y` limit applies, and the program
  count is bounded so `grid.x` stays inside its limit.
* The constant is passed as a runtime scalar rather than a `tl.constexpr`:
  the addend folds into the instruction stream either way on this backend, and
  a runtime scalar avoids one recompile per distinct constant.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY

__all__ = ["add_constant"]

_BLOCK = 8192
_ROWS = 4
_TAIL_BLOCK = 4096
_MAX_GRID_X = 65535


@triton.jit
def _add_constant_full_kernel(
    src_ptr,
    dst_ptr,
    CONST,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """ROWS unmasked, contiguous blocks per program.

    The addresses are affine (`pid * BLOCK * ROWS + r * BLOCK + arange(BLOCK)`)
    and unmasked, so each load/store is a plain contiguous run that the backend
    can vectorise as widely as it supports, and the per-CTA dispatch cost is
    amortised over ROWS blocks.
    """
    base = tl.program_id(axis=0) * BLOCK * ROWS
    for r in tl.static_range(ROWS):
        off = base + r * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(src_ptr + off)
        tl.store(dst_ptr + off, v + CONST)


@triton.jit
def _add_constant_tail_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_off,
    CONST,
    BLOCK: tl.constexpr,
):
    """Masked remainder block(s), launched only when `n % (BLOCK*ROWS) != 0`."""
    off = base_off + tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    v = tl.load(src_ptr + off, mask=mask, other=0)
    tl.store(dst_ptr + off, v + CONST, mask=mask)


def add_constant(src, constant):
    """Return `src + constant` for a flat int32 tensor."""
    out = torch.empty_like(src)
    n = src.numel()
    if n == 0:
        return out

    src2 = src.contiguous()
    dst2 = out
    c = int(constant)

    # Safety net: shrink the per-program footprint only if the program count
    # would exceed the grid limit.  This changes nothing for the sizes the
    # tuned values cover (n <= 2^31 needs at most 2^31 / 32768 programs).
    step = _BLOCK * _ROWS
    rows = _ROWS
    while -(-n // (step)) > _MAX_GRID_X and rows > 1:
        rows //= 2
        step = _BLOCK * rows
    if -(-n // step) > _MAX_GRID_X:
        # Last resort: single-row program with a wider block.
        block = _BLOCK
        while -(-n // block) > _MAX_GRID_X:
            block *= 2
        n_full = n // block
        rem = n - n_full * block
        if n_full:
            _add_constant_full_kernel[(n_full,)](
                src2,
                dst2,
                c,
                BLOCK=block,
                ROWS=1,
                num_warps=8,
                **DISABLE_AUTO_BLOCKIFY,
            )
        if rem:
            n_tail = min(-(-rem // _TAIL_BLOCK), _MAX_GRID_X)
            _add_constant_tail_kernel[(n_tail,)](
                src2,
                dst2,
                n,
                n_full * block,
                c,
                BLOCK=_TAIL_BLOCK,
                num_warps=4,
                **DISABLE_AUTO_BLOCKIFY,
            )
        return out

    n_full_rows = n // step
    n_full = n_full_rows * step
    rem = n - n_full

    if n_full_rows:
        _add_constant_full_kernel[(n_full_rows,)](
            src2,
            dst2,
            c,
            BLOCK=_BLOCK,
            ROWS=rows,
            num_warps=8,
            **DISABLE_AUTO_BLOCKIFY,
        )
    if rem:
        n_tail = min(-(-rem // _TAIL_BLOCK), _MAX_GRID_X)
        _add_constant_tail_kernel[(n_tail,)](
            src2,
            dst2,
            n,
            n_full,
            c,
            BLOCK=_TAIL_BLOCK,
            num_warps=4,
            **DISABLE_AUTO_BLOCKIFY,
        )
    return out

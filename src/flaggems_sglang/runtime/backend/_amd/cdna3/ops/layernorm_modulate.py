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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""layernorm_modulate for CDNA3 (gfx942)."""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.layernorm_modulate import (
    layernorm_modulate as _generic,
)

from ._bf16 import to_bf16
from ._tiles import layer_norm, load_row, scale_up, store_tile, tiling, to_fp32


@triton.jit(do_not_specialize=["S"])
def _kernel(X, SCALE, SHIFT, Y, S, T: tl.constexpr, META: tl.constexpr):
    EPS: tl.constexpr = META[0]
    N: tl.constexpr = META[1]
    FULL: tl.constexpr = META[2]
    D: tl.constexpr = T[0]
    TILES: tl.constexpr = T[4]
    b = tl.program_id(1)
    first = tl.program_id(0) * N
    xs = ()
    for i in tl.static_range(N):
        row = first + i
        # A partial last block rereads the last row and masks only its stores.
        if not FULL:
            row = tl.minimum(row, S - 1)
        xs += (load_row(X + (b * S + row) * D, T, ".cg"),)
    scale = to_fp32(load_row(SCALE + b * D, T, ""), T)
    shift = to_fp32(load_row(SHIFT + b * D, T, ""), T)
    for i in tl.static_range(N):
        z, inv = layer_norm(to_fp32(xs[i], T), T, EPS)
        row = first + i
        live = None if FULL else row < S
        for k in tl.static_range(TILES):
            y = to_bf16(scale_up(z[k] * inv, scale[k]) + shift[k])
            store_tile(Y + (b * S + row) * D, y, live, k, T)


def _launch(args, y, eps, b, s, d, rows, warps, waves):
    _kernel.run(
        *args,
        y,
        s,
        tiling(d, warps),
        (float(eps), rows, s % rows == 0),
        grid=((s + rows - 1) // rows, b),
        warmup=False,
        num_warps=warps,
        waves_per_eu=waves,
        enable_fp_fusion=False,
    )


def _config(b, s, d):
    """(rows per program, waves per program, waves per SIMD or 0 for any).

    A simple rule close to the fastest choices in sweeps on an MI308X. The rows
    of a program share a batch, so an odd s leaves one of them empty.
    """
    if b * s < 1024 or s % 2 and s < 8 or 5120 < d <= 6144:
        return 1, 1 if d <= 3072 else 8 if 6144 < d <= 8192 else 4, 0
    if d <= 4096:
        return 2, 1, 0 if d < 2048 else 3 if d <= 2560 else 2
    return (2, 2, 3) if d <= 5120 else (2, 8, 0) if d <= 8192 else (2, 4, 3)


def layernorm_modulate(x, scale, shift, eps):
    b, s, d = x.shape
    if (
        b * s == 0
        or b > 65536  # the limit of the grid's second axis
        or not 32 <= d <= 10240
        or d % 8
        or b * s * d >= 1 << 31
        or not all(
            t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (x, scale, shift)
        )
        or not eps > 0
    ):
        return _generic(x, scale, shift, eps)
    y = torch.empty_like(x)
    _launch((x, scale, shift), y, eps, b, s, d, *_config(b, s, d))
    return y


__all__ = ["layernorm_modulate"]

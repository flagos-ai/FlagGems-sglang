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

"""layernorm_scale_shift_gate_select01 for CDNA3 (gfx942)."""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.layernorm_scale_shift_gate_select01 import (
    layernorm_scale_shift_gate_select01 as _generic,
)

from ._bf16 import to_bf16
from ._tiles import (
    layer_norm,
    load_row,
    load_tile,
    scale_up,
    store_tile,
    tiling,
    to_fp32,
)


@triton.jit(do_not_specialize=["S"])
def _kernel(
    X,
    WEIGHT,
    BIAS,
    SCALE0,
    SHIFT0,
    GATE0,
    SCALE1,
    SHIFT1,
    GATE1,
    INDEX,
    Y,
    GATE,
    S,
    T: tl.constexpr,
    META: tl.constexpr,
):
    """A program per row of each output.

    The two halves of the grid run one after the other, which is faster than
    writing both outputs side by side.
    """
    EPS: tl.constexpr = META[0]
    AHEAD: tl.constexpr = META[1]
    D: tl.constexpr = T[0]
    TILES: tl.constexpr = T[4]
    b = tl.program_id(1)
    row = b * S + tl.program_id(0)
    at = row * D
    if tl.program_id(2) == 0:
        x = load_row(X + at, T, ".cg")
        pick = tl.load(INDEX + row) != 0
        z, inv = layer_norm(to_fp32(x, T), T, EPS)
        scale = tl.where(pick, SCALE1, SCALE0) + b * D
        shift = tl.where(pick, SHIFT1, SHIFT0) + b * D
        # Requests that wait for a store of the tile before cost a round trip
        # each, but hold fewer registers.
        if AHEAD:
            scales = load_row(scale, T, "")
            shifts = load_row(shift, T, "")
        for k in tl.static_range(TILES):
            v = z[k] * inv
            if WEIGHT is not None:
                v = v * load_tile(WEIGHT, k, T, "").to(tl.float32)
            if BIAS is not None:
                v = v + load_tile(BIAS, k, T, "").to(tl.float32)
            if AHEAD:
                s = scales[k].to(tl.float32)
                t = shifts[k].to(tl.float32)
            else:
                s = load_tile(scale, k, T, "").to(tl.float32)
                t = load_tile(shift, k, T, "").to(tl.float32)
            if WEIGHT is None and BIAS is None:
                v = scale_up(v, s)
            else:
                # An infinite weight or bias makes v infinite.
                v = v * (1.0 + s)
            store_tile(Y + at, to_bf16(v + t), None, k, T)
    else:
        pick = tl.load(INDEX + row) != 0
        g = load_row(tl.where(pick, GATE1, GATE0) + b * D, T, "")
        for k in tl.static_range(TILES):
            store_tile(GATE + at, g[k], None, k, T)


def _launch(args, y, gate, eps, b, s, d, warps, ahead):
    _kernel.run(
        *args,
        y,
        gate,
        s,
        tiling(d, warps),
        (float(eps), bool(ahead)),
        grid=(s, b, 2),
        warmup=False,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def _config(b, s, d):
    """(waves per program, whether to request scale and shift ahead).

    A simple rule close to the fastest choices in sweeps on an MI308X.
    """
    if b * s < 1024:
        return 1 if d <= 3072 else 4, True
    return 1 if d <= 4096 else 2 if d <= 7168 else 4, d > 2560


def layernorm_scale_shift_gate_select01(
    x, weight, bias, scale0, shift0, gate0, scale1, shift1, gate1, index, eps
):
    args = (x, weight, bias, scale0, shift0, gate0, scale1, shift1, gate1)
    b, s, d = x.shape
    if (
        b * s == 0
        or b > 65536  # the limit of the grid's second axis
        or not 32 <= d <= 16384
        or d % 8
        or b * s * d >= 1 << 31
        or not all(
            t is None or (t.dtype == torch.bfloat16 and t.is_contiguous())
            for t in args
        )
        or not index.is_contiguous()
        or not eps > 0
    ):
        return _generic(*args, index, eps)
    y, gate = torch.empty_like(x), torch.empty_like(x)
    _launch((*args, index), y, gate, eps, b, s, d, *_config(b, s, d))
    return y, gate


__all__ = ["layernorm_scale_shift_gate_select01"]

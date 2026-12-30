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

"""qwen4_hc_scale_silu for CDNA3 (gfx942)."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flaggems_sglang.ops.qwen4_hc_scale_silu import (
    qwen4_hc_scale_silu as _generic,
)

from ._bf16 import round_to_bf16

_LANES = 128


@triton.jit
def _silu_bf16(m):
    """bf16 of -m / (1 + exp(m)) for m that holds bf16 values.

    The exponential and the reciprocal take 16 cycles each, most of the time
    of this kernel, and every other instruction counts as well. Rounding ties
    away from zero saves one: of all bf16 inputs only subnormal ones reach a
    tie. The factor 9 / 32 keeps the reciprocal a normal number for every
    finite exponential, and with it the result is that of the generic op for
    all other inputs.
    """
    e = libdevice.fast_expf(m)
    y = libdevice.fast_dividef(m * -0.28125, tl.math.fma(e, 0.28125, 0.28125))
    y = (y.to(tl.uint32, bitcast=True) + 0x8000) >> 16
    return y.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit(do_not_specialize=["N"])
def _kernel(X, OUT, N, META: tl.constexpr):
    """Lanes take 8 neighbouring columns each, along the rows of x and on into
    the next one, so that every wave is full at any width. N counts such
    groups, G is their number per row, or 0 for a contiguous x."""
    HC: tl.constexpr = META[0]
    G: tl.constexpr = META[1]
    STRIDE: tl.constexpr = META[2]
    FULL: tl.constexpr = META[3]
    LANES: tl.constexpr = META[4]
    first = tl.program_id(0) * LANES
    group = first + tl.arange(0, LANES)
    start = group * 8
    if G > 0:
        g = first % G + tl.arange(0, LANES)
        down = (g.to(tl.uint32) // G).to(tl.int32)
        start = (first // G) * STRIDE + g * 8 + down * (STRIDE - G * 8)
    i = tl.arange(0, 8)[None, :]
    if FULL:
        x = tl.load(X + start[:, None] + i)
    else:
        x = tl.load(X + start[:, None] + i, (group < N)[:, None], other=0.0)
    m = x.to(tl.float32) * (-1.0 / HC)
    # Division by a power of two is exact but for subnormal results, where
    # skipping the rounding can cost the last place.
    if HC & (HC - 1) != 0:
        m = round_to_bf16(m)
    if FULL:
        tl.store(OUT + group[:, None] * 8 + i, _silu_bf16(m))
    else:
        mask = (group < N)[:, None]
        tl.store(OUT + group[:, None] * 8 + i, _silu_bf16(m), mask)


def _launch(args, out, n, d):
    x, hc = args
    flat = x.is_contiguous()
    groups = n * d // 8
    _kernel.run(
        x,
        out,
        groups,
        (
            hc,
            0 if flat else d // 8,
            0 if flat else x.stride(0),
            groups % _LANES == 0,
            _LANES,
        ),
        grid=((groups + _LANES - 1) // _LANES,),
        warmup=False,
        num_warps=_LANES // 64,
        enable_fp_fusion=False,
    )


def qwen4_hc_scale_silu(x, hc_count):
    if not (
        x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.stride(1) == 1
        and x.stride(0) >= x.shape[1]
        and (x.numel() if x.is_contiguous() else x.shape[1]) % 8 == 0
        and x.numel() > 0
        and x.shape[0] * x.stride(0) < 1 << 31
        and isinstance(hc_count, int)
        and 1 <= hc_count < 1 << 14
    ):
        return _generic(x, hc_count)
    out = torch.empty_like(x)
    _launch((x, hc_count), out, *x.shape)
    return out


__all__ = ["qwen4_hc_scale_silu"]

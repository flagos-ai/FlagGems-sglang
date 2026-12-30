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

"""qwen4_hc_inject_combine for CDNA3 (gfx942)."""

import functools

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.qwen4_hc_inject_combine import (
    can_use_hc_inject_triton as _can_use_triton,
)
from flaggems_sglang.ops.qwen4_hc_inject_combine import (
    qwen4_hc_inject_combine as _generic,
)

from ._bf16 import round_to_bf16, sigmoid, to_bf16
from ._tiles import load_row, store_tile, tiling


@triton.jit
def injection_weight(logits, HC: tl.constexpr):
    """2 * bf16(sigmoid(bf16(logits / HC))) of bf16 logits, in fp32."""
    s = logits.to(tl.float32) * (1.0 / HC)
    # Division by a power of two is exact but for subnormals, whose sigmoid is
    # 0.5 either way.
    if HC & (HC - 1) != 0:
        s = round_to_bf16(s)
    return 2.0 * round_to_bf16(sigmoid(s))


@triton.jit
def _kernel(
    LOGITS,
    BLOCK,
    RESIDUAL,
    OUT,
    STRIDE,
    T: tl.constexpr,
    HC: tl.constexpr,
    D: tl.constexpr,
):
    """All branches of a row, or of a part of it, per program: they share one
    read of the block output. T is the tiling of a part."""
    PART: tl.constexpr = T[0]
    TILES: tl.constexpr = T[4]
    row = tl.program_id(0)
    part = tl.program_id(1) * PART
    at = row * (HC * D) + part
    residual = ()
    for j in tl.static_range(HC):
        residual += (load_row(RESIDUAL + at + j * D, T, ".cg"),)
    block = load_row(BLOCK + row * D + part, T, ".cg")
    weight = ()
    for j in tl.static_range(HC):
        logit = tl.load(LOGITS + row.to(tl.int64) * STRIDE + j)
        weight += (injection_weight(logit, HC),)
    for k in tl.static_range(TILES):
        b = block[k].to(tl.float32)
        for j in tl.static_range(HC):
            r = residual[j][k].to(tl.float32)
            y = to_bf16(r + round_to_bf16(b * weight[j]))
            store_tile(OUT + at + j * D, y, None, k, T)


def _launch(args, out, n, hc, d, parts, warps):
    logits = args[0]
    _kernel.run(
        *args,
        out,
        logits.stride(-2),
        tiling(d // parts, warps),
        hc,
        d,
        grid=(n, parts),
        warmup=False,
        num_warps=warps,
        enable_fp_fusion=False,
    )


@functools.lru_cache(maxsize=4096)
def _config(n, hc, d):
    """(parts of a row, waves per program). A simple rule close to the fastest
    choices in sweeps on an MI308X."""
    size = n * hc * d
    waves = 0
    if size <= 1 << 19:
        # Little work: more and shorter programs.
        waves, columns = 4, (4096 if size <= 1 << 18 else 8192) // hc
    elif size > 1 << 24:
        columns = 7168
    elif d % 2048 == 0:
        # Parts that are one tile of 8 columns a lane, here and below.
        waves, columns = 4, 2048
    elif d % 1024 == 0:
        waves, columns = 4 if size <= 1 << 20 else 2, 1024
    else:
        columns = 4096
    least = -(-d // columns)
    even = [k for k in range(least, 2 * least + 1) if d % (8 * k) == 0]
    parts = even[0] if even else 1
    if waves == 0:
        one, two = (2048, 8192) if size <= 1 << 24 else (4096, 14336)
        each = hc * d // parts
        waves = 1 if each <= one else 2 if each <= two else 4
    return parts, waves


def qwen4_hc_inject_combine(
    injection_logits, block_output, residual, hc_count
):
    args = (injection_logits, block_output, residual)
    d = block_output.shape[-1]
    if (
        not isinstance(hc_count, int)
        or not 1 <= hc_count <= 8
        or not all(t.dtype == torch.bfloat16 for t in args)
        or not 32 <= d <= 16384
        or not 0 < residual.numel() < 1 << 31
        # Accesses to rows of other widths are split. That needs more data to
        # pay and more registers, too many for the longest rows.
        or d % 8
        and (residual.numel() < 1 << 19 or hc_count * d > 20480)
        or injection_logits.shape != (*block_output.shape[:-1], hc_count)
        or residual.shape != (*block_output.shape[:-1], hc_count * d)
        or not _can_use_triton(*args)
    ):
        return _generic(*args, hc_count)
    out = torch.empty_like(residual)
    shape = (block_output.numel() // d, hc_count, d)
    _launch(args, out, *shape, *_config(*shape))
    return out


__all__ = ["qwen4_hc_inject_combine"]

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

"""zimage_qk_rmsnorm for CDNA3 (gfx942).

The generic launch gives each program 8 head rows with 8 warps. A gfx942
wave has 64 lanes, so a 128-wide bf16 head leaves 2 elements (4 bytes) per
thread, too few loads in flight per lane to approach full bandwidth. Here
one wave normalizes 2 KB of the tensor per program (8 rows of a 128-wide
bf16 head, 4 of an fp32 one), 32 bytes per thread, 16-bit data streams
through non-temporal loads and stores, and with a bf16 weight the bf16
output is rounded without Triton's NaN select (see _bf16). The arithmetic
matches the generic kernel. On [1, S, 32, 128] bf16 the benchmark lengths
from 1024 run 2.4-3.7x faster (316.6 to 85.6 us at 16384, the memory floor
of the MI308X), lengths up to 128 stay at the launch floor, and no case of
a sweep over head dims 64-1024, fp32, fp16 and strided inputs is slower.
Rows wider than 2 KB keep the generic launch.
"""

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.zimage_qk_rmsnorm import zimage_qk_rmsnorm as _generic

from ._bf16 import to_bf16

_WAVE_BYTES = 2048


@triton.jit
def _qk_rmsnorm_kernel(
    X,
    O,
    W,
    n_rows,
    token_stride,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    FLAT: tl.constexpr,
    EVEN: tl.constexpr,
    STREAM: tl.constexpr,
    BF16: tl.constexpr,
):
    LM: tl.constexpr = ".cg" if STREAM else ""
    SM: tl.constexpr = ".cs" if STREAM else ""
    FULL: tl.constexpr = EVEN and D == BLOCK
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
    if FLAT:
        in_offs = rows[:, None] * D + cols[None, :]
        out_offs = in_offs
    else:
        in_offs = (
            (rows // H)[:, None] * token_stride
            + (rows % H)[:, None] * D
            + cols[None, :]
        )
        out_offs = rows[:, None] * D + cols[None, :]
    mask = (rows < n_rows)[:, None] & (cols < D)[None, :]
    if FULL:
        x = tl.load(X + in_offs, cache_modifier=LM)
        w = tl.load(W + cols)
    else:
        x = tl.load(X + in_offs, mask, other=0.0, cache_modifier=LM)
        w = tl.load(W + cols, cols < D, other=0.0)
    x = x.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * rstd[:, None] * w.to(tl.float32)[None, :]
    if BF16:
        y = to_bf16(y)
    if FULL:
        tl.store(O + out_offs, y, cache_modifier=SM)
    else:
        tl.store(O + out_offs, y, mask, cache_modifier=SM)


def zimage_qk_rmsnorm(x, weight, eps):
    B, S, H, D = x.shape
    block = 1 << (D - 1).bit_length()
    row_bytes = block * x.element_size()
    if row_bytes > _WAVE_BYTES:
        return _generic(x, weight, eps)

    heads_packed = H == 1 or (x.stride(-1) == 1 and x.stride(-2) == D)
    if B == 1:
        tokens_uniform, token_stride = True, x.stride(1)
    elif S == 1:
        tokens_uniform, token_stride = True, x.stride(0)
    else:
        tokens_uniform = x.stride(0) == x.stride(1) * S
        token_stride = x.stride(1)
    if not heads_packed or not tokens_uniform:
        x = x.contiguous()
        token_stride = H * D

    out = torch.empty((B, S, H, D), dtype=x.dtype, device=x.device)
    n_rows = B * S * H
    if n_rows == 0:
        return out

    rows = _WAVE_BYTES // row_bytes
    _qk_rmsnorm_kernel[((n_rows + rows - 1) // rows,)](
        x,
        out,
        weight,
        n_rows,
        token_stride,
        eps,
        H=H,
        D=D,
        BLOCK=block,
        ROWS=rows,
        FLAT=(token_stride == H * D),
        EVEN=(n_rows % rows == 0),
        STREAM=(x.element_size() == 2),
        BF16=bool(
            x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and eps == eps
        ),
        num_warps=1,
    )
    return out


__all__ = ["zimage_qk_rmsnorm"]

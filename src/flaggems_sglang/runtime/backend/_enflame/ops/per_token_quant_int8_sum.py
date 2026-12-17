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

import torch
import triton
import triton.language as tl

_MAX_GRID_X = 65535


@triton.jit
def _quant_sum_row_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    u_ptr,
    M,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    CAL_SUM: tl.constexpr,
    EVEN_N: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    for row in tl.range(pid, M, num_progs):
        if WIDE:
            row_base = row.to(tl.int64) * N
        else:
            row_base = row * N
        offs = row_base + cols
        if EVEN_N:
            x = tl.load(x_ptr + offs).to(tl.float32)
        else:
            x = tl.load(x_ptr + offs, mask=cols < N, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-10)
        scaled = x * (127.0 / amax)
        q = tl.where(scaled < 0.0, scaled - 0.5, scaled + 0.5).to(tl.int32)
        qi = q.to(tl.int8)
        if EVEN_N:
            tl.store(q_ptr + offs, qi)
        else:
            tl.store(q_ptr + offs, qi, mask=cols < N)
        tl.store(s_ptr + row, amax / 127.0)
        if CAL_SUM:
            tl.store(u_ptr + row, tl.sum(x, axis=0))


def per_token_quant_int8_sum(x, scale_dtype, cal_sum):
    shape = x.shape
    row_shape = shape[:-1]
    n = shape[-1]
    m = row_shape.numel()
    q = x.new_empty(shape, dtype=torch.int8)
    scales = x.new_empty(row_shape + (1,), dtype=scale_dtype)
    sums = x.new_empty(row_shape) if cal_sum else None
    if m and n:
        block = triton.next_power_of_2(n)
        grid = (min(m, _MAX_GRID_X),)
        _quant_sum_row_kernel[grid](
            x,
            q,
            scales,
            sums if cal_sum else q,
            m,
            N=n,
            BLOCK=block,
            CAL_SUM=bool(cal_sum),
            EVEN_N=(block == n),
            WIDE=(m * n > 2147483647),
            num_warps=8 if block >= 4096 else 4,
            num_stages=1,
        )
    return (q, scales, sums) if cal_sum else (q, scales)


__all__ = ["per_token_quant_int8_sum"]

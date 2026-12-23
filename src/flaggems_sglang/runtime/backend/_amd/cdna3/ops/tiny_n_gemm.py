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

"""tiny_n_gemm for CDNA3 (gfx942).

When there are at least as many 16x16 output tiles as CUs, the generic op
runs its dot kernel without a K split, with 512-wide K blocks and 4 stages:
three 32 KB buffers of x and w, 96 KB, over the 64 KB of LDS on a gfx942 CU,
so Triton refuses to launch it (OutOfResources) for those shapes (m=4,
n=2048, k=4096 for example).

For m > 1 this version uses 16x32 tiles, 256-wide K blocks, one stage and
2 warps, and splits K (generic split-K and reduce kernels) so the launch has
about four programs per CU (320 on the MI308X): the split count starts from
the largest power of two up to 16 that fits, then drops to the number of
non-empty K chunks. Past two tiles per CU, or when K is too short to split,
the generic dot kernel runs unsplit with the same tile. On a grid of 72
shapes (m 2-16, n 256-4096, k 2048-7168) this is within 6% of the best
launch of these kernels on average and 20% at worst. For m == 1 with up to
1536 output columns the generic GEMV kernel runs with 2048-wide K blocks,
4 warps and a single stage, over 2 (n < 1024) or 4 output columns per
program: up to 1.14x faster than its generic launch and within 1% of it at
worst over 24 shapes. Wider m == 1 shapes use the generic op; its launch is
the faster one from 2048 columns on, so 1536 is a conservative cutoff.
"""

import torch
import triton

from flaggems_sglang.ops.tiny_n_gemm import (
    _tiny_n_dot_kernel,
    _tiny_n_dot_splitk_kernel,
    _tiny_n_gemv_kernel,
    _tiny_n_reduce_kernel,
)
from flaggems_sglang.ops.tiny_n_gemm import tiny_n_gemm as _generic
from flaggems_sglang.utils.device_info import get_sm_count

_BLOCK_M = 16
_BLOCK_N = 32
_BLOCK_K = 256
_PROGRAMS_PER_CU = 4
_GEMV_N_MAX = 1536


def tiny_n_gemm(x, w, out_dtype):
    m, k = x.shape
    n, k2 = w.shape
    assert k == k2, "tiny_n_gemm: x and w must share the K dimension"
    if m == 1 and n > _GEMV_N_MAX:
        return _generic(x, w, out_dtype)

    x = x.contiguous()
    w = w.contiguous()
    out = torch.empty((m, n), device=x.device, dtype=out_dtype)

    if m == 1:
        block_n = 2 if n < 1024 else 4
        block_k = min(2048, triton.next_power_of_2(max(k, 16)))
        _tiny_n_gemv_kernel[(triton.cdiv(n, block_n),)](
            x,
            w,
            out,
            n,
            k,
            w.stride(0),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            EVEN_K=(k % block_k == 0),
            num_warps=4,
            num_stages=1,
        )
        return out

    block_k = min(_BLOCK_K, triton.next_power_of_2(max(k, 16)))
    tiles = triton.cdiv(m, _BLOCK_M) * triton.cdiv(n, _BLOCK_N)
    target = _PROGRAMS_PER_CU * get_sm_count()
    split_k = 1
    while split_k < 16 and tiles * split_k * 2 <= target:
        split_k *= 2
    while split_k > 1 and triton.cdiv(k, split_k) < block_k:
        split_k //= 2
    if split_k == 1:
        _tiny_n_dot_kernel[(tiles,)](
            x,
            w,
            out,
            m,
            n,
            k,
            x.stride(0),
            w.stride(0),
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=block_k,
            EVEN_K=(k % block_k == 0),
            EVEN_N=(n % _BLOCK_N == 0),
            IEEE=(out_dtype == torch.float32),
            num_warps=2,
            num_stages=1,
        )
        return out
    k_steps = triton.cdiv(triton.cdiv(k, split_k), block_k)
    split_k = triton.cdiv(k, k_steps * block_k)
    part = torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
    _tiny_n_dot_splitk_kernel[(tiles * split_k,)](
        x,
        w,
        part,
        m,
        n,
        k,
        split_k,
        k_steps,
        x.stride(0),
        w.stride(0),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=block_k,
        EVEN_K=(k % block_k == 0),
        IEEE=(out_dtype == torch.float32),
        num_warps=2,
        num_stages=1,
    )
    total = m * n
    _tiny_n_reduce_kernel[(triton.cdiv(total, 256),)](
        part,
        out,
        total,
        split_k,
        BLOCK=256,
        num_warps=1,
        num_stages=1,
    )
    return out


__all__ = ["tiny_n_gemm"]

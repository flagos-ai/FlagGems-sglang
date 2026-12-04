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

"""grouped_gemm for CDNA3 (gfx942).

On HIP the generic op sends up to 512 tokens with 9-32 rows per expert and
K >= 1024 (even K) to _bf16dot61, whose inline assembly issues
v_dot2_f32_bf16. gfx942 has no such instruction, so the kernel fails to
assemble; odd K goes to _gemv_multi, an FMA kernel. For 16-bit inputs both
are replaced here by the generic MFMA tile kernel (_gemm) with 16x64 tiles,
128-wide K blocks, 4 warps and 2 stages. Over 60 shapes of that range
(m 128-512, n 256-2048, K 1024-4096, 8-32 experts) it is 1.9-11.8x faster
than _gemv_multi and within 5% of the best tested _gemm or split-K launch on
average (24% at worst). fp32 inputs take _gemv_multi, which keeps fp32
products where tl.dot would round them to xf32 (max error 6e-6 instead of
1e-2 at m=128, n=256, K=1024), at the cost of the slower FMA kernel and one
compile per token count (M is a constexpr there). Other shapes use the
generic op.
"""

import torch
import triton

from flaggems_sglang.ops.grouped_gemm import _gemm, _gemv_multi
from flaggems_sglang.ops.grouped_gemm import grouped_gemm as _generic


def grouped_gemm(
    a,
    b,
    num_experts,
    num_tokens_per_expert,
    expert_token_offs,
    expert_block_offs,
    expert_block_schedule,
):
    m, k = a.shape
    if m <= 512 and k >= 1024 and 8 < m // num_experts <= 32:
        n = b.shape[1]
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        if a.element_size() != 2:
            _gemv_multi[
                (triton.cdiv(m, 4) + num_experts + 2, triton.cdiv(n, 16))
            ](
                a,
                b,
                out,
                expert_token_offs,
                m,
                n,
                k,
                num_experts,
                triton.next_power_of_2(num_experts + 2),
                4,
                16,
                256,
                num_warps=4,
                num_stages=1,
            )
            return out
        bm, bn, bk = 16, 64, 128
        _gemm[(triton.cdiv(m, bm) + num_experts + 2, triton.cdiv(n, bn))](
            a,
            b,
            out,
            expert_token_offs,
            m,
            n,
            k,
            num_experts,
            triton.next_power_of_2(num_experts),
            bm,
            bn,
            bk,
            n % bn != 0 or k % bk != 0,
            num_warps=4,
            num_stages=2,
        )
        return out
    return _generic(
        a,
        b,
        num_experts,
        num_tokens_per_expert,
        expert_token_offs,
        expert_block_offs,
        expert_block_schedule,
    )


__all__ = ["grouped_gemm"]

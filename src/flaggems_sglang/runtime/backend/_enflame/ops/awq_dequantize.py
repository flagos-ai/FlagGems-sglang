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

import triton
import triton.language as tl


@triton.jit
def _awq_dequantize_kernel(
    Q,
    S,
    Z,
    Output,
    N,
    W8,
    G,
    Q0,
    Q1,
    S0,
    S1,
    Z0,
    Z1,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for blk in tl.range(pid, num_blocks, num_progs):
        i = blk * BLOCK + tl.arange(0, BLOCK)
        mask = i < N
        r = i // W8
        c = i - r * W8
        word = c // 8
        nib = c % 8
        q = tl.load(Q + r * Q0 + word * Q1, mask=mask, other=0)
        z = tl.load(Z + (r // G) * Z0 + word * Z1, mask=mask, other=0)
        s = tl.load(S + (r // G) * S0 + c * S1, mask=mask, other=0)
        sh = (nib & 1) * 16 + (nib & 6) * 2
        v = ((q >> sh) & 15) - ((z >> sh) & 15)
        tl.store(Output + i, v.to(tl.float16) * s, mask=mask)


def awq_dequantize(qweight, scales, zeros):
    k, w = qweight.shape
    g = k // scales.shape[0]
    out = scales.new_empty((k, w * 8))
    n = k * w * 8
    if n == 0:
        return out
    q0, q1 = qweight.stride()
    s0, s1 = scales.stride()
    z0, z1 = zeros.stride()
    block = 1024
    grid = (min(triton.cdiv(n, block), 65535),)
    _awq_dequantize_kernel[grid](
        qweight,
        scales,
        zeros,
        out,
        n,
        w * 8,
        g,
        q0,
        q1,
        s0,
        s1,
        z0,
        z1,
        BLOCK=block,
    )
    return out


__all__ = ["awq_dequantize"]

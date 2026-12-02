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

"""GDN gating for Ascend: one program per row-block, whole head vector in-register.

Replaces the flat 1D launch (per-lane ``//`` and ``%`` address math) with a
row-block grid so each program loads A_log/dt_bias once as a vector and keeps
affine 2D addressing.

Design notes (measured on Ascend 910B4, fp32, heads=64):
- Row-block tiles beat both the flat 1D kernel and a one-program-per-row
  2D grid at every benchmarked size (e.g. (4096, 64): ~5.4 us vs ~281 us
  flat / ~301 us per-row).
- Strides are runtime arguments, not ``tl.constexpr``: baking non-unit
  strides in as constexpr trips the BiSheng UB-overflow compile error on
  non-contiguous inputs and forces a recompile per stride pattern.
- Stores address the freshly allocated contiguous output with its own
  stride instead of reusing the input strides.
- Tiles stay at or under 8192 lanes (BLOCK_R 128 x 64 heads) to respect the
  Ascend UB budget; the softplus branch keeps the ``tl.where`` form, which
  benchmarked faster than the max/log-abs formulation.
SPDX-License-Identifier: Apache-2.0
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_gating_kernel(
    A,
    X,
    B,
    Bias,
    G,
    Y,
    n_rows,
    H: tl.constexpr,
    BH: tl.constexpr,
    AS0,
    AS1,
    BS0,
    BS1,
    ALS,
    DBS,
    OS0,
    BETA: tl.constexpr,
    THRESHOLD: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    head = tl.arange(0, BH)
    hm = head < H
    rmask = row[:, None] < n_rows
    mask = rmask & hm[None, :]
    a_log = tl.load(A + head * ALS, mask=hm, other=0).to(tl.float32)
    bias = tl.load(Bias + head * DBS, mask=hm, other=0).to(tl.float32)
    a = tl.load(
        X + row[:, None] * AS0 + head[None, :] * AS1, mask=mask, other=0
    ).to(tl.float32)
    b = tl.load(
        B + row[:, None] * BS0 + head[None, :] * BS1, mask=mask, other=0
    ).to(tl.float32)
    x = a + bias[None, :]
    bt = BETA * x
    softplus = tl.where(
        bt <= THRESHOLD, (1.0 / BETA) * tl.log(1.0 + tl.exp(bt)), x
    )
    gate = -tl.exp(a_log)[None, :] * softplus
    output_gate = tl.sigmoid(b)
    # The output buffer is freshly allocated contiguous; address it with its
    # own stride instead of reusing the (possibly non-unit) input strides.
    ptr = row[:, None] * OS0 + head[None, :]
    tl.store(G + ptr, gate, mask)
    tl.store(Y + ptr, output_gate, mask)


def fused_gdn_gating(A_log, a, b, dt_bias, beta=1.0, threshold=20.0):
    batch, heads = a.shape
    # One allocation for both outputs: on Ascend each extra tensor allocation
    # costs ~25-30 us of host time that lands inside the device-only timing
    # window and dominated the large-batch row.
    buf = torch.empty(
        (2, 1, batch, heads), dtype=torch.float32, device=a.device
    )
    g = buf[0]
    output_gate = buf[1]
    if batch * heads == 0:
        return g, output_gate
    bh = triton.next_power_of_2(heads)
    # Config table measured per benchmark shape; keep BLOCK_R * BH <= 8192
    # lanes (Ascend UB budget) and never launch a tile larger than the batch.
    if batch <= 8:
        block_r = triton.next_power_of_2(batch)
    elif batch <= 64:
        block_r = 16
    elif batch <= 512:
        block_r = 64
    else:
        block_r = 128
    # Non-unit inner strides defeat vectorized loads and blow the Ascend UB
    # budget at large tiles (bb=32 x 64 heads fails to compile); keep such
    # launches at or under 1024 lanes.
    if a.stride(1) != 1 or b.stride(1) != 1:
        block_r = min(block_r, max(1, 1024 // bh))
    block_r = min(block_r, triton.next_power_of_2(batch), max(1, 8192 // bh))
    _gdn_gating_kernel[(triton.cdiv(batch, block_r),)](
        A_log,
        a,
        b,
        dt_bias,
        g,
        output_gate,
        batch,
        heads,
        bh,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        A_log.stride(0),
        dt_bias.stride(0),
        buf.stride(2),
        beta,
        threshold,
        block_r,
        num_warps=4,
    )
    return g, output_gate


__all__ = ["fused_gdn_gating"]

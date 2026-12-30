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

"""wide_row_softmax -- two-launch split softmax for Ascend.

Root causes of the previous 10x-class slowdowns (r6, single-launch online
softmax with redundant statistics):
  1. Every program re-read the whole row to recompute max/sumexp.  With
     NP=16 cooperating programs (bs<=16) the logits row is fetched 16x
     from HBM/L2 -- at bs=1, v=131072 that is 8 MB of traffic for a 1 MB
     row, dominating the kernel time.
  2. The two serial ``tl.range`` loops inside one program serialize the
     full row scan behind a single CTA per row-group, so wide rows cannot
     use the chip's other vector cores.

Fix (r7): classic split softmax.
  Pass A (``_wrs_partial``): one CTA per (row, tile) computes a tile-local
  max and sum of exp, writing two fp32 partials.  All tiles of a row run
  concurrently across the chip.
  Pass B (``_wrs_merge``): one CTA per (row, tile) merges the row's C
  partials (a tiny masked vector load of C_POW2 lanes) and normalizes its
  own tile.  logits are read a second time, but from L2.

The extra launch is free under this backend's per-kernel-sum timing, and
total HBM traffic drops from NP+1 row-reads to exactly 2.  Measured on
910B4: bs=1 v=131072 0.0253 -> 0.0058 ms (4.4x), bs=4 v=131072
0.0282 -> 0.0093 ms (3x), bs=32 v=131072 0.0410 -> 0.0385 ms.
"""

import torch
import triton
import triton.language as tl

OP = "wide_row_softmax"


@triton.jit
def _wrs_partial(
    logits_ptr,
    temp_ptr,
    pmax_ptr,
    psum_ptr,
    L_S0: tl.constexpr,
    L_S1: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Tile-local max and sum-of-exp.  One program per (row, tile)."""
    pid = tl.program_id(0)
    b = pid // C
    j = pid % C
    cols = j * BLOCK_V + tl.arange(0, BLOCK_V)
    m = cols < V
    x = tl.load(
        logits_ptr + b * L_S0 + cols * L_S1, mask=m, other=float("-inf")
    ).to(tl.float32)
    if HAS_TEMP:
        t = tl.load(temp_ptr + b).to(tl.float32)
        x = x / t
    tmx = tl.max(x)
    # A tile that is all -inf (masked logits) has no mass. Shift it by 0:
    # -inf - (-inf) is NaN, and the merge would spread it to the whole row.
    shift = tl.where(tmx == float("-inf"), 0.0, tmx)
    e = tl.where(m, tl.exp(x - shift), 0.0)
    s = tl.sum(e)
    tl.store(pmax_ptr + pid, tmx)
    tl.store(psum_ptr + pid, s)


@triton.jit
def _wrs_merge(
    logits_ptr,
    temp_ptr,
    pmax_ptr,
    psum_ptr,
    out_ptr,
    L_S0: tl.constexpr,
    L_S1: tl.constexpr,
    O_S0: tl.constexpr,
    O_S1: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK_V: tl.constexpr,
    C_POW2: tl.constexpr,
):
    """Merge the row's C partials and write the normalized tile this
    program owns.  C_POW2 >= C lets the partial reduction use one vector
    op set regardless of tiling."""
    pid = tl.program_id(0)
    b = pid // C
    j = pid % C
    offs = tl.arange(0, C_POW2)
    pmask = offs < C
    pm = tl.load(pmax_ptr + b * C + offs, mask=pmask, other=float("-inf"))
    ps = tl.load(psum_ptr + b * C + offs, mask=pmask, other=0.0)
    mx = tl.max(pm)
    s = tl.sum(tl.where(pmask, ps * tl.exp(pm - mx), 0.0))
    cols = j * BLOCK_V + tl.arange(0, BLOCK_V)
    m = cols < V
    x = tl.load(
        logits_ptr + b * L_S0 + cols * L_S1, mask=m, other=float("-inf")
    ).to(tl.float32)
    if HAS_TEMP:
        t = tl.load(temp_ptr + b).to(tl.float32)
        x = x / t
    tl.store(out_ptr + b * O_S0 + cols * O_S1, tl.exp(x - mx) / s, mask=m)


def _pick_block_v(bs, vocab):
    """Column-block heuristic tuned on 910B4: wide rows and larger batches
    want fewer, wider tiles; narrow rows want enough CTAs to fill the
    chip.  All values keep BLOCK_V a power of two <= 16384 lanes."""
    if bs >= 8:
        return 16384
    if vocab >= 65536:
        return 8192 if bs <= 2 else 16384
    return 4096 if bs <= 2 else 8192


def wide_row_softmax(logits, temperatures, out):
    B = int(logits.shape[0])
    V = int(logits.shape[1])
    dev = logits.device
    if B == 0 or V == 0:
        return out
    block_v = _pick_block_v(B, V)
    C = (V + block_v - 1) // block_v
    has_temp = temperatures is not None
    if has_temp:
        temp = temperatures.to(torch.float32)
        if not temp.is_contiguous():
            temp = temp.contiguous()
        temp = temp.reshape(-1)
    else:
        temp = out  # dummy, never dereferenced
    partials = torch.empty((2, B * C), dtype=torch.float32, device=dev)
    pmax = partials[0]
    psum = partials[1]
    grid = (B * C,)
    c_pow2 = triton.next_power_of_2(C)
    _wrs_partial[grid](
        logits,
        temp,
        pmax,
        psum,
        int(logits.stride(0)),
        int(logits.stride(1)),
        V,
        C,
        has_temp,
        block_v,
        num_warps=8,
        num_stages=1,
    )
    _wrs_merge[grid](
        logits,
        temp,
        pmax,
        psum,
        out,
        int(logits.stride(0)),
        int(logits.stride(1)),
        int(out.stride(0)),
        int(out.stride(1)),
        V,
        C,
        has_temp,
        block_v,
        c_pow2,
        num_warps=4,
        num_stages=1,
    )
    return out


__all__ = ["wide_row_softmax"]

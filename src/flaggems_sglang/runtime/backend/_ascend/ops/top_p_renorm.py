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

"""top_p_renorm — top-p (nucleus) renormalization of probability rows.

FlashInfer threshold semantics: sort ascending, drop the prefix whose
cumulative mass is below ``1 - p``, keep every tie at the pivot, then
rescale the kept mass to 1:

    sorted = sort(probs)
    cutoff = first idx where cumsum(sorted) >= 1 - p
    pivot  = sorted[cutoff]
    out    = where(probs >= pivot, probs, 0) / sum(where(...))

The pivot is found without materialising the sort: a binary search over the
monotone integer key of float32 bit patterns (the classic radix-order
transform ``key = bits >= 0 ? bits : ~bits``), where each probe is one cheap
O(vocab) scan accumulating ``mass(x <= pivot)``.

Optimization strategy (v2, tuned for Ascend 910B4):
    The previous kernel recomputed the nearest element below/above each probe
    (two extra full-row min/max reductions per iteration) to interpolate the
    next proposal. On 910B4 those reductions dominate the iteration cost
    (~43us vs ~16us for the plain scan). This version runs a plain binary
    search on the bit-pattern key with a single fused where+sum scan per
    iteration, then one pass for the kept mass and one pass to write the
    renormalized row.
"""

import torch
import triton
import triton.language as tl

BLOCK = 4096
NUM_WARPS = 4
NUM_STAGES = 2


@triton.jit
def _top_p_select_binary(
    P,
    T,
    O,
    V: tl.constexpr,
    S0,
    S1,
    TS,
    IS_TENSOR: tl.constexpr,
    SINGLE: tl.constexpr,
    PV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    if IS_TENSOR:
        ti = 0 if SINGLE else row * TS
        p = tl.load(T + ti).to(tl.float32)
    else:
        p = tl.full((), PV, tl.float32)
    target = 1.0 - p

    # ---- Pass 1: total mass + min/max (search bounds) ----
    low = tl.full((), float("inf"), tl.float32)
    high = tl.full((), 0.0, tl.float32)
    mass_hi = tl.full((BLOCK,), 0.0, tl.float32)
    for start in range(triton.cdiv(V, BLOCK)):
        cols = start * BLOCK + offsets
        valid = cols < V
        x = tl.load(P + row * S0 + cols * S1, valid, other=0).to(tl.float32)
        low = tl.minimum(low, tl.min(tl.where(valid, x, float("inf")), 0))
        high = tl.maximum(high, tl.max(tl.where(valid, x, 0.0), 0))
        mass_hi += tl.where(valid, x, 0.0)
    mass = tl.sum(mass_hi, 0)

    # Monotone integer key of a float bit pattern (radix-order transform):
    # non-negative floats keep their bits, negatives are complemented.
    lo_key = low.to(tl.int32, bitcast=True)
    lo_key = tl.where(lo_key < 0, ~lo_key, lo_key)
    lo_key = tl.where(lo_key == -2147483648, 0, lo_key)  # -0.0 -> 0
    hi_key = high.to(tl.int32, bitcast=True)
    hi_key = tl.where(hi_key < 0, ~hi_key, hi_key)

    # ---- Pass 2: binary search for the smallest key with mass(<= v) >= target ----
    if target > 0:
        while lo_key < hi_key:
            mid = lo_key + (hi_key - lo_key) // 2
            mid = tl.where(mid < 0, ~mid, mid)  # invert key -> bits
            pivot = mid.to(tl.float32, bitcast=True)
            m = tl.full((BLOCK,), 0.0, tl.float32)
            for start in range(triton.cdiv(V, BLOCK)):
                cols = start * BLOCK + offsets
                valid = cols < V
                x = tl.load(P + row * S0 + cols * S1, valid, other=0).to(tl.float32)
                m += tl.where(x <= pivot, x, 0.0)
            enough = tl.sum(m, 0) >= target
            hi_key = tl.where(enough, mid, hi_key)
            lo_key = tl.where(enough, lo_key, mid + 1)

    pivot = tl.where(lo_key < 0, ~lo_key, lo_key).to(
        tl.float32, bitcast=True
    )

    # ---- Pass 3: kept mass = mass(x >= pivot) ----
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for start in range(triton.cdiv(V, BLOCK)):
        cols = start * BLOCK + offsets
        valid = cols < V
        x = tl.load(P + row * S0 + cols * S1, valid, other=0).to(tl.float32)
        total += tl.where(valid & (x >= pivot), x, 0.0)
    denom = tl.sum(total, 0)

    # ---- Pass 4: write renormalized row ----
    for start in range(triton.cdiv(V, BLOCK)):
        cols = start * BLOCK + offsets
        valid = cols < V
        x = tl.load(P + row * S0 + cols * S1, valid, other=0).to(tl.float32)
        y = tl.where(x >= pivot, x / denom, 0.0)
        tl.store(O + row * V + cols, y, valid)


def top_p_renorm(probs, top_p):
    batch, vocab = probs.shape
    out = torch.empty((batch, vocab), dtype=torch.float32, device=probs.device)
    is_tensor = isinstance(top_p, torch.Tensor)
    if is_tensor:
        values = top_p.to(device=probs.device).reshape(-1)
        single = values.numel() == 1
        stride = values.stride(0)
        scalar = 0.0
    else:
        values = probs
        single = True
        stride = 0
        scalar = float(top_p)
    if batch > 0 and vocab > 0:
        _top_p_select_binary[(batch,)](
            probs,
            values,
            out,
            vocab,
            probs.stride(0),
            probs.stride(1),
            stride,
            is_tensor,
            single,
            scalar,
            BLOCK,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
    return out


__all__ = ["top_p_renorm"]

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

"""Append ``s`` fused shared-expert columns to a top-k routing table.

The naive shape of this op -- "copy k columns, then write one extra column" --
is store bound on Ascend.  Row ``i`` of the output starts at
``i * (k + s) * 4`` bytes, so every row's copy is a 32 B burst at a 36 B
stride, and the appended column is a lone 4 B scatter.  Measured on the
910B with ``do_bench_npu`` at m = 16384, storing both outputs that way costs
~20 us by itself, already more than the whole ``torch.cat`` reference, which
is why the row-at-a-time kernel used to lose to it.

This kernel instead copies *groups* of G rows.  A group's ``G * k`` source
lanes are one contiguous read, and its ``G * (k + s)`` destination lanes are
one contiguous write, so both sides become dense bursts.  The appended
columns are placed in registers: ``tl.gather`` along axis 1 permutes the
loaded group tile into the padded layout, and lanes that land on an appended
column are overwritten with ``N + j`` / ``scale`` afterwards.  ``tl.gather``
is only lowered for floating-point types on this backend, so the int32 ids
are bitcast to float32 for the permutation (a lossless round trip).

Lane ``q`` of a group covers row ``q // (k + s)``, column ``q % (k + s)``;
its source lane is ``(q // (k + s)) * k + q % (k + s)``, clamped into the
loaded tile so the index stays in range for the appended lanes.  Clamped
values never reach the output -- ``tl.where`` replaces them.
"""

import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY


@triton.jit
def _grouped(
    IdsPtr,
    W,
    OI,
    OW,
    M: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NC: tl.constexpr,
    R: tl.constexpr,
    EXACT: tl.constexpr,
):
    """Copy R groups of G rows each, permuting in registers.

    ``NC`` is the power of two covering ``G * (K + S)`` lanes and is used as
    the tile width on both sides; ``G * K <= NC``, so the read is the same
    tile with its upper lanes masked off.
    """
    pid = tl.program_id(0)
    t = pid * R + tl.arange(0, R)
    NK: tl.constexpr = G * K
    GW: tl.constexpr = G * (K + S)
    q = tl.arange(0, NC)
    grow = q // (K + S)
    lcol = q - grow * (K + S)
    # lane -> source lane within the loaded group tile
    sidx = tl.minimum(grow * K + lcol, NK - 1)
    src = t[:, None] * NK + q[None, :]
    out = t[:, None] * GW + q[None, :]
    if EXACT:
        lmask = q[None, :] < NK
        omask = q[None, :] < GW
    else:
        lmask = (q[None, :] < NK) & (src < M * K)
        omask = (q[None, :] < GW) & (out < M * (K + S))
    ids = tl.load(IdsPtr + src, lmask, other=0)
    weights = tl.load(W + src, lmask, other=0.0)
    perm = tl.broadcast_to(sidx[None, :], (R, NC))
    ids = tl.gather(ids.to(tl.float32, bitcast=True), perm, 1)
    ids = ids.to(tl.int32, bitcast=True)
    weights = tl.gather(weights, perm, 1)
    tl.store(
        OI + out,
        tl.where(lcol[None, :] < K, ids, N + lcol[None, :] - K),
        omask,
    )
    tl.store(
        OW + out,
        tl.where(lcol[None, :] < K, weights, SCALE),
        omask,
    )


# ``(rows up to, G, R)``, calibrated on the 910B with ``do_bench_npu`` event
# timing over m in {1, 8, 64, 512, 4096, 16384}.  Small m needs no grouping --
# the tile is worth one row's lanes -- and the large shapes want the widest
# group: G rows per group turns the store into a single G * (K + S) lane run
# (32 rows = 1152 B).  Past G = 32 the win comes from lengthening the group
# rather than the tile (m = 16384: G = 128/R = 4 is 6.8 us, G = 32/R = 16 is
# 7.3 us), so R stays small once G is wide.
_TIERS = (
    (16, 8, 1),
    (64, 32, 1),
    (1024, 32, 2),
    (8192, 64, 4),
    (1 << 62, 128, 4),
)

# Lanes a program may hold.  Both the load and the store tile are NC lanes
# wide and bishengir rejects the wider combinations ("Ub overflow"), so R is
# shortened to fit whenever NC is large.
_MAX_TILE = 8192


def _pick(m, k, s):
    """Pick (G, R), then shrink them until they tile the m rows exactly."""
    g, r = _TIERS[-1][1], _TIERS[-1][2]
    for lim, tier_g, tier_r in _TIERS:
        if m <= lim:
            g, r = tier_g, tier_r
            break
    g = min(g, max(1, m))
    while r > 1 and triton.next_power_of_2(g * (k + s)) * r > _MAX_TILE:
        r //= 2
    while g > 1 and (m % g or (m // g) % r):
        if (m // g) % r:
            r //= 2
            if r == 0:
                r, g = 1, g // 2
        else:
            g //= 2
    return g, r


def fused_append_shared_experts(
    topk_ids, topk_weights, num_fused_shared_experts, scale_factor, N
):
    m, k = topk_ids.shape
    s = num_fused_shared_experts
    if s <= 0:
        return (topk_ids, topk_weights)
    ids = topk_ids.new_empty((m, k + s))
    weights = topk_weights.new_empty((m, k + s))
    if m:
        g, r = _pick(m, k, s)
        nprog = triton.cdiv(m, g * r)
        _grouped[(nprog,)](
            topk_ids,
            topk_weights,
            ids,
            weights,
            m,
            k,
            s,
            scale_factor,
            N,
            g,
            triton.next_power_of_2(g * (k + s)),
            r,
            m % (g * r) == 0,
            **DISABLE_AUTO_BLOCKIFY,
        )
    return (ids, weights)


__all__ = ["fused_append_shared_experts"]

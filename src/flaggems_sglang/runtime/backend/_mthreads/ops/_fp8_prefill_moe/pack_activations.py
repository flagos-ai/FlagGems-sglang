# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pack local FP8 activations and their group scales in expert order."""

import triton
import triton.language as tl


@triton.jit
def _pack_activations(
    A,
    AS,
    W,
    ROUTES,
    POST,
    SKIP,
    PA,
    PS,
    PM,
    V,
    PSS0: tl.constexpr,
    PSS1: tl.constexpr,
    K: tl.constexpr,
    TK: tl.constexpr,
    ASS0: tl.constexpr,
    ASS1: tl.constexpr,
    ROUTED: tl.constexpr,
    GRID: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr = False,
):
    active = tl.load(POST) - tl.load(SKIP)
    rows = tl.cdiv(active, BM)
    blocks = rows * (K // BK)
    job = tl.program_id(0)
    while job < blocks:
        tile = job // (K // BK)
        ki = job % (K // BK)
        m = tile * BM + tl.arange(0, BM)
        k = ki * BK + tl.arange(0, BK)
        r = tl.load(ROUTES + m, mask=(m < active) & (m < PM), other=-1)
        good = (m < active) & (r >= 0) & (r < V)
        ar = r // TK
        if WIDE_OFFSETS:
            m = m.to(tl.int64)
            ar = ar.to(tl.int64)
        av = tl.load(
            A + ar[:, None] * K + k[None, :],
            mask=good[:, None] & (k[None, :] < K),
            other=0,
        )
        tl.store(
            PA + m[:, None] * K + k[None, :],
            av,
            mask=(m[:, None] < active) & (k[None, :] < K),
        )
        sc = tl.load(AS + ar * ASS0 + ki * ASS1, mask=good, other=0)
        if ROUTED:
            sc *= tl.load(W + r, mask=good, other=0)
        tl.store(PS + m * PSS0 + ki * PSS1, sc, mask=m < active)
        job += GRID


@triton.jit
def pack_activations(
    A,
    AS,
    W,
    ROUTES,
    LAYOUT,
    POST,
    SKIP,
    PA,
    PS,
    PM: tl.constexpr,
    V: tl.constexpr,
    PSS0: tl.constexpr,
    PSS1: tl.constexpr,
    K: tl.constexpr,
    TK: tl.constexpr,
    ASS0: tl.constexpr,
    ASS1: tl.constexpr,
    ROUTED: tl.constexpr,
    GRID: tl.constexpr,
    BM: tl.constexpr = 32,
    BK: tl.constexpr = 128,
):
    _pack_activations(
        A,
        AS,
        W,
        ROUTES,
        POST,
        SKIP,
        PA,
        PS,
        PM,
        V,
        PSS0,
        PSS1,
        K,
        TK,
        ASS0,
        ASS1,
        ROUTED,
        GRID,
        BM,
        BK,
    )


@triton.jit(do_not_specialize=["PM", "V"])
def pack_activations_eager(
    A,
    AS,
    W,
    ROUTES,
    POST,
    SKIP,
    PA,
    PS,
    PM,
    V,
    PSS0: tl.constexpr,
    PSS1: tl.constexpr,
    K: tl.constexpr,
    TK: tl.constexpr,
    ASS0: tl.constexpr,
    ASS1: tl.constexpr,
    ROUTED: tl.constexpr,
    GRID: tl.constexpr,
    BM: tl.constexpr = 32,
    BK: tl.constexpr = 128,
    WIDE_OFFSETS: tl.constexpr = False,
):
    _pack_activations(
        A,
        AS,
        W,
        ROUTES,
        POST,
        SKIP,
        PA,
        PS,
        PM,
        V,
        PSS0,
        PSS1,
        K,
        TK,
        ASS0,
        ASS1,
        ROUTED,
        GRID,
        BM,
        BK,
        WIDE_OFFSETS,
    )

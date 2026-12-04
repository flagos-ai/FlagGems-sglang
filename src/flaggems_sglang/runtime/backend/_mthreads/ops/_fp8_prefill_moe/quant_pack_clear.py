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

"""Fuse the existing BF16 group128 quantizer with expert-major packing.

Native clamped SwishGLU stays outside this kernel. Max/reciprocal/FP8-cast
semantics match the pinned raw quantizer. No routing weight enters scales.
"""

import triton
import triton.language as tl

from .moe_candidate import zero_invalid


@triton.jit
def quant_pack_clear(
    H,
    IDS,
    ROUTES,
    POST,
    PA,
    PS,
    C,
    V: tl.constexpr,
    PM: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    GRID: tl.constexpr,
    BM: tl.constexpr,
):
    active = tl.load(POST)
    groups: tl.constexpr = K // 128
    jobs = tl.cdiv(active, BM) * groups
    job = tl.program_id(0)
    while job < jobs:
        tile, group = job // groups, job % groups
        m = tile * BM + tl.arange(0, BM)
        k = group * 128 + tl.arange(0, 128)
        r = tl.load(ROUTES + m, (m < active) & (m < PM), other=V)
        good = (m < active) & (r >= 0) & (r < V)
        x = tl.load(
            H + r[:, None] * K + k[None, :], good[:, None], other=0.0
        ).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10) / 448.0
        q = tl.minimum(tl.maximum(x * (1.0 / scale[:, None]), -448.0), 448.0)
        tl.store(
            PA + m[:, None] * K + k[None, :],
            q,
            (m[:, None] < active) & (m[:, None] < PM),
        )
        tl.store(
            PS + m * PS0 + group * PS1,
            tl.where(good, scale, 0.0),
            (m < active) & (m < PM),
        )
        job += GRID
    # Disjoint output storage; same invalid-only clear as the existing Plan.
    zero_invalid(IDS, C, V, N, GRID, 4096)

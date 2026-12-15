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

"""Compose existing integer routing/bitwise-pack JITs; GEMM is unchanged.

Expert labels depend only on the completed prefix kernel, so they may execute
alongside route scattering. Pack and invalid-output clearing write disjoint
buffers and need no cross-CTA dependency. Consumers run after kernel completion.
"""

import torch
import triton
import triton.language as tl

from .moe_candidate import route_experts, route_scatter, zero_invalid
from .moe_metadata_fused import partial_and_route_init, reduce_prefix_cursor
from .moe_prefetch import Plan as PrefetchPlan
from .pack_activations import pack_activations


@triton.jit
def scatter_and_experts(
    IDS,
    CURSOR,
    OFFSETS,
    ROUTES,
    COUNTS,
    EXPERTS,
    V: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
):
    route_scatter(IDS, CURSOR, OFFSETS, ROUTES, V, E, 256)
    if tl.program_id(0) < E:
        route_experts(COUNTS, OFFSETS, EXPERTS, E, BM, 256)


@triton.jit
def pack_and_clear(
    A,
    AS,
    W,
    IDS,
    ROUTES,
    POST,
    SKIP,
    PA,
    PS,
    C,
    PM: tl.constexpr,
    V: tl.constexpr,
    PSS0: tl.constexpr,
    PSS1: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    TK: tl.constexpr,
    ASS0: tl.constexpr,
    ASS1: tl.constexpr,
    GRID: tl.constexpr,
):
    pack_activations(
        A,
        AS,
        W,
        ROUTES,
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
        False,
        GRID,
    )
    # Exactly the previous invalid-only clear predicate; no new output contract.
    zero_invalid(IDS, C, V, N, GRID, 4096)


class Plan(PrefetchPlan):
    def metadata(self):
        partial_and_route_init[(self.histogram_shards,)](
            self.d["topk_ids"],
            self.partial_histogram,
            self.routes,
            self.V,
            self.routes.numel(),
            self.E,
            self.histogram_shards,
            1024,
            num_warps=4,
        )
        reduce_prefix_cursor[(1,)](
            self.partial_histogram,
            self.counts,
            self.offsets,
            self.post,
            self.cursor,
            self.histogram_shards,
            self.E,
            self.bm,
            num_warps=4,
        )
        scatter_and_experts[(max(triton.cdiv(self.V, 256), self.E),)](
            self.d["topk_ids"],
            self.cursor,
            self.offsets,
            self.routes,
            self.counts,
            self.experts,
            self.V,
            self.E,
            self.bm,
            num_warps=4,
        )

    def pack_clear(self):
        d = self.d
        pack_and_clear[(240,)](
            d["A"].view(torch.uint8),
            d["A_scale"],
            d["topk_weights"],
            d["topk_ids"],
            self.routes,
            self.post,
            self.skip,
            self.PA.view(torch.uint8),
            self.PS,
            self.C,
            self.PM,
            self.V,
            *self.PS.stride(),
            self.K,
            self.N,
            self.meta["top_k"],
            *d["A_scale"].stride(),
            240,
            num_warps=4,
        )

    def __call__(self):
        self.metadata()
        self.pack_clear()
        return self.compute()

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

"""GPU-only partial histograms and initialization; GEMM arithmetic unchanged.

One launch writes private histogram shards and initializes the route padding.
A second launch reduces shards, constructs offsets and clears scatter cursors.
The existing scatter, expert labels, pack, invalid clear and TLE GEMM follow.
"""

import torch
import triton
import triton.language as tl

from .moe_candidate import route_experts, route_scatter
from .moe_packed_tme_scale_first import Plan as PackedPlan


@triton.jit
def partial_and_route_init(
    IDS,
    PARTIAL,
    ROUTES,
    V: tl.constexpr,
    CAP: tl.constexpr,
    E: tl.constexpr,
    SHARDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    r = pid * BLOCK + lane
    e = tl.load(IDS + r, r < V, other=-1)
    histogram = tl.histogram(tl.where((e >= 0) & (e < E), e, 63), 64)
    tl.store(PARTIAL + pid * 64 + tl.arange(0, 64), histogram)
    for base in range(pid * BLOCK, CAP, SHARDS * BLOCK):
        offset = base + lane
        tl.store(ROUTES + offset, V, offset < CAP)


@triton.jit
def reduce_prefix_cursor(
    PARTIAL,
    COUNTS,
    OFFSETS,
    POST,
    CURSOR,
    SHARDS: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
):
    expert = tl.arange(0, 64)
    count = tl.zeros((64,), tl.int32)
    for base in range(0, SHARDS, 16):
        shard = base + tl.arange(0, 16)
        value = tl.load(
            PARTIAL + shard[:, None] * 64 + expert[None, :],
            (shard[:, None] < SHARDS) & (expert[None, :] < E),
            other=0,
        )
        count += tl.sum(value, axis=0)
    padded = tl.cdiv(count, BM) * BM
    end = tl.cumsum(padded)
    tl.store(COUNTS + expert, count)
    tl.store(OFFSETS + expert, end - padded, expert < E)
    tl.store(POST, tl.sum(padded))
    tl.store(CURSOR + expert, 0)


class Plan(PackedPlan):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.histogram_shards = triton.cdiv(self.V, 1024)
        self.partial_histogram = torch.empty(
            (self.histogram_shards, 64),
            dtype=torch.int32,
            device=self.C.device,
        )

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
        route_scatter[(triton.cdiv(self.V, 256),)](
            self.d["topk_ids"],
            self.cursor,
            self.offsets,
            self.routes,
            self.V,
            self.E,
            256,
            num_warps=4,
        )
        route_experts[(self.E,)](
            self.counts,
            self.offsets,
            self.experts,
            self.E,
            self.bm,
            256,
            num_warps=4,
        )

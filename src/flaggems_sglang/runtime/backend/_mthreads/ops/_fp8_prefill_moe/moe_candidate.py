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

"""Routing metadata and scratch for the MP31 FP8 expert projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _validate_local_experts(IDS, STATUS, V, E: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(IDS + r, r < V, other=-1)
    if tl.sum((e >= E).to(tl.int32), 0) != 0:
        tl.atomic_max(STATUS, 1, sem="relaxed")


def validate_local_experts(ids, experts, status):
    status.zero_()
    _validate_local_experts[(triton.cdiv(ids.numel(), 256),)](
        ids, status, ids.numel(), experts, 256, num_warps=4
    )


@triton.jit
def _count_routes(
    IDS, COUNTS, V, E: tl.constexpr, B: tl.constexpr, CHECK_IDS: tl.constexpr
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(IDS + r, r < V, other=-1)
    if CHECK_IDS:
        # Leave bin 63 for remote routes and padding. Bin 62 counts invalid IDs.
        tl.static_assert(E <= 62)
        index = tl.where(e >= E, 62, tl.where(e >= 0, e, 63))
    else:
        index = tl.where((e >= 0) & (e < E), e, 63)
    h = tl.histogram(index, 64)
    i = tl.arange(0, 64)
    write = i < E
    if CHECK_IDS:
        write |= (i == 62) & (h != 0)
    tl.atomic_add(COUNTS + i, h, write, sem="relaxed")


@triton.jit
def count_routes(
    IDS, COUNTS, V: tl.constexpr, E: tl.constexpr, B: tl.constexpr
):
    _count_routes(IDS, COUNTS, V, E, B, False)


@triton.jit(do_not_specialize=["V"])
def count_routes_eager(IDS, COUNTS, V, E: tl.constexpr, B: tl.constexpr):
    _count_routes(IDS, COUNTS, V, E, B, True)


@triton.jit
def prefix_routes(
    COUNTS,
    OFFSETS,
    POST,
    E: tl.constexpr,
    BM: tl.constexpr,
    CHECK_IDS: tl.constexpr = False,
):
    e = tl.arange(0, 64)
    c = tl.load(COUNTS + e, e < E, other=0)
    padded = tl.cdiv(c, BM) * BM
    end = tl.cumsum(padded)
    tl.store(OFFSETS + e, end - padded, e < E)
    tl.store(POST, tl.sum(padded))
    if CHECK_IDS:
        tl.store(POST + 1, tl.load(COUNTS + 62) != 0)


@triton.jit
def _route_scatter(
    IDS, CURSOR, OFFSETS, ROUTES, V, E: tl.constexpr, B: tl.constexpr
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(IDS + r, r < V, other=-1)
    valid = (r < V) & (e >= 0) & (e < E)
    base = tl.load(OFFSETS + e, valid, other=0)
    pos = tl.atomic_add(CURSOR + e, 1, valid, sem="relaxed")
    tl.store(ROUTES + base + pos, r, valid)


@triton.jit
def route_scatter(
    IDS,
    CURSOR,
    OFFSETS,
    ROUTES,
    V: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
):
    _route_scatter(IDS, CURSOR, OFFSETS, ROUTES, V, E, B)


@triton.jit(do_not_specialize=["V"])
def route_scatter_eager(
    IDS, CURSOR, OFFSETS, ROUTES, V, E: tl.constexpr, B: tl.constexpr
):
    _route_scatter(IDS, CURSOR, OFFSETS, ROUTES, V, E, B)


@triton.jit
def route_experts(
    COUNTS,
    OFFSETS,
    EXPERTS,
    E: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
):
    e = tl.program_id(0)
    count = tl.load(COUNTS + e)
    start = tl.load(OFFSETS + e) // BM
    for base in range(0, tl.cdiv(count, BM), B):
        i = base + tl.arange(0, B)
        tl.store(EXPERTS + start + i, e, i < tl.cdiv(count, BM))


@triton.jit
def zero_invalid(
    IDS,
    C,
    V: tl.constexpr,
    N: tl.constexpr,
    GRID: tl.constexpr,
    B: tl.constexpr,
    E: tl.constexpr = 36,
):
    for base in range(tl.program_id(0) * B, V * N, GRID * B):
        i = base + tl.arange(0, B)
        e = tl.load(IDS + i // N, i < V * N, other=0)
        tl.store(C + i, 0, (i < V * N) & ((e < 0) | (e >= E)))


class Plan:
    def __init__(
        self,
        data,
        meta,
        bm=64,
        bn=128,
        warps=4,
        stages=1,
        tle=False,
        grid=240,
        group=1,
        options=None,
    ):
        self.d, self.meta = data, meta
        A, B, ids = data["A"], data["B"], data["topk_ids"]
        assert A.dtype == B.dtype == torch.float8_e4m3fn
        assert A.is_contiguous() and B.is_contiguous()
        self.V, self.E, self.K, self.N = (
            ids.numel(),
            B.shape[0],
            B.shape[2],
            B.shape[1],
        )
        assert self.E < 63 and self.K % 128 == self.N % 128 == 0
        assert meta["top_k"] * A.shape[0] == self.V
        assert ids.dtype == torch.int32 and ids.is_contiguous()
        assert (
            data["A_scale"].dtype
            == data["B_scale"].dtype
            == data["topk_weights"].dtype
            == torch.float32
        )
        assert tuple(data["A_scale"].shape) == (A.shape[0], self.K // 128)
        assert tuple(data["B_scale"].shape) == (
            self.E,
            self.N // 128,
            self.K // 128,
        )
        assert (
            data["B_scale"].is_contiguous()
            and data["topk_weights"].is_contiguous()
        )
        assert data["topk_weights"].numel() == self.V
        assert all(t.device == A.device for t in data.values())
        # Pointer offsets intentionally stay within signed int32, which removes
        # unnecessary wide index arithmetic in this bounded serving domain.
        assert (
            max(self.E * self.N * self.K, self.V * self.N, A.numel()) < 2**31
        )
        self.bm, self.bn, self.warps, self.stages = bm, bn, warps, stages
        self.tle, self.grid, self.group, self.options = (
            tle,
            grid,
            group,
            options or {},
        )
        cap = triton.cdiv(self.V + self.E * (bm - 1), bm) * bm

        def alloc(shape):
            return torch.empty(shape, dtype=torch.int32, device=A.device)

        self.counts, self.offsets, self.cursor = (
            alloc((64,)),
            alloc((64,)),
            alloc((64,)),
        )
        self.routes, self.experts, self.post = (
            alloc((cap,)),
            alloc((cap // bm,)),
            alloc((1,)),
        )
        self.C = torch.empty(
            (self.V, self.N), dtype=torch.bfloat16, device=A.device
        )
        self.last_kernel = None

    def metadata(self):
        self.counts.zero_()
        count_routes[(triton.cdiv(self.V, 1024),)](
            self.d["topk_ids"], self.counts, self.V, self.E, 1024, num_warps=4
        )
        prefix_routes[(1,)](
            self.counts, self.offsets, self.post, self.E, self.bm, num_warps=4
        )
        self.cursor.zero_()
        self.routes.fill_(self.V)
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

    def clear(self):
        zero_invalid[(240,)](
            self.d["topk_ids"], self.C, self.V, self.N, 240, 4096, num_warps=4
        )

    def __call__(self):
        self.metadata()
        self.clear()
        return self.compute()

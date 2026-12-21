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

"""Packed MP31 SwiGLU quantization and double-buffered expert down projection."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit(do_not_specialize=["V"])
def packed_down_tme_double_buffer(
    AD,
    BD,
    AS,
    BS,
    W,
    ROUTES,
    EXPERTS,
    POST,
    C,
    K: tl.constexpr,
    N: tl.constexpr,
    V,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    TK: tl.constexpr,
    ROUTED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GRID: tl.constexpr,
    TLE: tl.constexpr,
    GROUP: tl.constexpr = 1,
    WIDE_OFFSETS: tl.constexpr = False,
):
    tl.static_assert(K % 512 == 0)
    active = tl.load(POST)
    nm = tl.cdiv(active, BM)
    nn: tl.constexpr = tl.cdiv(N, BN)
    a_even = tle.gpu.alloc((BM, 128), tl.float8e4nv)
    b_even = tle.gpu.alloc((BN, 128), tl.float8e4nv)
    a_odd = tle.gpu.alloc((BM, 128), tl.float8e4nv)
    b_odd = tle.gpu.alloc((BN, 128), tl.float8e4nv)
    ready_ae = tle.gpu.alloc_barrier(expect_bytes=BM * 128)
    ready_be = tle.gpu.alloc_barrier(expect_bytes=BN * 128)
    ready_ao = tle.gpu.alloc_barrier(expect_bytes=BM * 128)
    ready_bo = tle.gpu.alloc_barrier(expect_bytes=BN * 128)

    for job in range(tl.program_id(0), nm * nn, GRID):
        first = job // (GROUP * nn) * GROUP
        gm = tl.minimum(nm - first, GROUP)
        pm = first + job % (GROUP * nn) % gm
        pn = job % (GROUP * nn) // gm
        expert = tl.load(EXPERTS + pm)
        rows = pm * BM + tl.arange(0, BM)
        cols = pn * BN + tl.arange(0, BN)
        route = tl.load(ROUTES + rows)
        bs_off = expert * (N // 128) * (K // 128) + (cols // 128) * (K // 128)
        as_off = rows * AS0
        b_row = expert * N + pn * BN
        a_row = pm * BM
        acc = tl.zeros((BM, BN), tl.float32)

        tle.gpu.copy(AD, a_even, (BM, 128), (a_row, 0), barrier=ready_ae)
        tle.gpu.copy(BD, b_even, (BN, 128), (b_row, 0), barrier=ready_be)
        for phase in range(K // 256):
            even = 2 * phase
            odd = even + 1
            tle.gpu.copy(
                AD, a_odd, (BM, 128), (a_row, odd * 128), barrier=ready_ao
            )
            tle.gpu.copy(
                BD, b_odd, (BN, 128), (b_row, odd * 128), barrier=ready_bo
            )
            asc = tl.load(AS + as_off + even * AS1, route < V, other=0)
            bsc = tl.load(BS + bs_off + even, cols < N, other=0)
            tle.gpu.barrier_wait(ready_ae, phaseIdx=phase)
            tle.gpu.barrier_wait(ready_be, phaseIdx=phase)
            part = tle.gpu.wgmma(
                a_even, b_even, tl.zeros((BM, BN), tl.float32), trans_b=True
            )
            part = tle.gpu.wgmma_wait(0, part)
            acc += part * (asc[:, None] * bsc[None, :])

            if odd + 1 < K // 128:
                tle.gpu.copy(
                    AD,
                    a_even,
                    (BM, 128),
                    (a_row, (odd + 1) * 128),
                    barrier=ready_ae,
                )
                tle.gpu.copy(
                    BD,
                    b_even,
                    (BN, 128),
                    (b_row, (odd + 1) * 128),
                    barrier=ready_be,
                )
            asc = tl.load(AS + as_off + odd * AS1, route < V, other=0)
            bsc = tl.load(BS + bs_off + odd, cols < N, other=0)
            tle.gpu.barrier_wait(ready_ao, phaseIdx=phase)
            tle.gpu.barrier_wait(ready_bo, phaseIdx=phase)
            part = tle.gpu.wgmma(
                a_odd, b_odd, tl.zeros((BM, BN), tl.float32), trans_b=True
            )
            part = tle.gpu.wgmma_wait(0, part)
            acc += part * (asc[:, None] * bsc[None, :])

        if ROUTED:
            weight = tl.load(W + route, route < V, other=0)
            acc *= weight[:, None]
        output_rows = rows.to(tl.int64) if WIDE_OFFSETS else rows
        tl.store(
            C + output_rows[:, None] * N + cols[None, :],
            acc.to(tl.bfloat16),
            (route[:, None] < V) & (cols[None, :] < N),
        )


@triton.jit(do_not_specialize=["active", "max_route"])
def silu_groups(
    up,
    routes,
    out,
    scale_out,
    active,
    max_route,
    hidden: tl.constexpr,
    rm: tl.constexpr,
    groups: tl.constexpr,
    reciprocal: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr = False,
):
    row = tl.program_id(0) * rm + tl.arange(0, rm)
    group_head = tl.program_id(1) * groups
    col = group_head * 128 + tl.arange(0, groups * 128)
    route = tl.load(routes + row, row < active, other=-1)
    valid = (row < active) & (route >= 0) & (route < max_route)
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
    address = row[:, None] * (2 * hidden) + col[None, :]
    g = tl.load(up + address, valid[:, None], other=0).to(tl.float32)
    v = tl.load(up + address + hidden, valid[:, None], other=0).to(tl.float32)
    g = tl.minimum(g, 10.0)
    v = tl.minimum(10.0, tl.maximum(-10.0, v))
    x = (
        ((g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32) * v)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    x = tl.reshape(x, (rm, groups, 128))
    scale = tl.maximum(tl.max(tl.abs(x), axis=2), 1.0e-10) / 448.0
    if reciprocal:
        y = x * (1.0 / scale[:, :, None])
    else:
        y = x / scale[:, :, None]
    q = (
        tl.minimum(448.0, tl.maximum(-448.0, y))
        .to(tl.float8e4nv)
        .reshape((rm, groups * 128))
    )
    tl.store(
        out + row[:, None] * hidden + col[None, :], q, row[:, None] < active
    )
    new_groups = group_head + tl.arange(0, groups)
    tl.store(
        scale_out + row[:, None] * (hidden // 128) + new_groups[None, :],
        scale,
        row[:, None] < active,
    )

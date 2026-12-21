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

"""MP31 TME operand overlap; retain K128 FP32 accumulation order exactly.

Each ping/pong barrier has its own monotonically advancing phase across the
persistent CTA's output tiles. A shared operand is reused only after its prior
WGMMA has completed. This is an isolated candidate, never a serving default.
"""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from .moe_metadata_fused import Plan as MetadataPlan


@triton.jit
def persistent_moe_prefetch(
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
    V: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    TK: tl.constexpr,
    ROUTED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GRID: tl.constexpr,
    GROUP: tl.constexpr = 1,
):
    active = tl.load(POST)
    nm = tl.cdiv(active, BM)
    nn: tl.constexpr = tl.cdiv(N, BN)
    sa0 = tle.gpu.alloc((BM, 128), tl.float8e4nv)
    sb0 = tle.gpu.alloc((BN, 128), tl.float8e4nv)
    sa1 = tle.gpu.alloc((BM, 128), tl.float8e4nv)
    sb1 = tle.gpu.alloc((BN, 128), tl.float8e4nv)
    ba0 = tle.gpu.alloc_barrier(expect_bytes=BM * 128)
    bb0 = tle.gpu.alloc_barrier(expect_bytes=BN * 128)
    ba1 = tle.gpu.alloc_barrier(expect_bytes=BM * 128)
    bb1 = tle.gpu.alloc_barrier(expect_bytes=BN * 128)
    pid = tl.program_id(0)
    for job in range(pid, nm * nn, GRID):
        group = job // (GROUP * nn)
        first = group * GROUP
        gm = tl.minimum(nm - first, GROUP)
        pm = first + job % (GROUP * nn) % gm
        pn = job % (GROUP * nn) // gm
        r = tl.load(ROUTES + pm * BM + tl.arange(0, BM))
        e = tl.load(EXPERTS + pm)
        ar = pm * BM + tl.arange(0, BM)
        n = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        tile_sequence = (job - pid) // GRID
        tle.gpu.copy(AD, sa0, (BM, 128), (pm * BM, 0), barrier=ba0)
        tle.gpu.copy(BD, sb0, (BN, 128), (e * N + pn * BN, 0), barrier=bb0)
        for kb in range(K // 128):
            asc = tl.load(AS + ar * AS0 + kb * AS1, r < V, other=0)
            bsc = tl.load(
                BS
                + e * (N // 128) * (K // 128)
                + (n // 128) * (K // 128)
                + kb,
                n < N,
                other=0,
            )
            phase = tile_sequence * (K // 256) + kb // 2
            if kb % 2 == 0:
                tle.gpu.barrier_wait(ba0, phaseIdx=phase)
                tle.gpu.barrier_wait(bb0, phaseIdx=phase)
                if kb + 1 < K // 128:
                    tle.gpu.copy(
                        AD,
                        sa1,
                        (BM, 128),
                        (pm * BM, (kb + 1) * 128),
                        barrier=ba1,
                    )
                    tle.gpu.copy(
                        BD,
                        sb1,
                        (BN, 128),
                        (e * N + pn * BN, (kb + 1) * 128),
                        barrier=bb1,
                    )
                part = tle.gpu.wgmma(
                    sa0, sb0, tl.zeros((BM, BN), tl.float32), trans_b=True
                )
                part = tle.gpu.wgmma_wait(0, part)
            else:
                tle.gpu.barrier_wait(ba1, phaseIdx=phase)
                tle.gpu.barrier_wait(bb1, phaseIdx=phase)
                if kb + 1 < K // 128:
                    tle.gpu.copy(
                        AD,
                        sa0,
                        (BM, 128),
                        (pm * BM, (kb + 1) * 128),
                        barrier=ba0,
                    )
                    tle.gpu.copy(
                        BD,
                        sb0,
                        (BN, 128),
                        (e * N + pn * BN, (kb + 1) * 128),
                        barrier=bb0,
                    )
                part = tle.gpu.wgmma(
                    sa1, sb1, tl.zeros((BM, BN), tl.float32), trans_b=True
                )
                part = tle.gpu.wgmma_wait(0, part)
            acc += part * (asc[:, None] * bsc[None, :])
        if ROUTED:
            acc *= tl.load(W + r, r < V, other=0)[:, None]
        tl.store(
            C + r[:, None] * N + n[None, :],
            acc.to(tl.bfloat16),
            (r[:, None] < V) & (n[None, :] < N),
        )


class Plan(MetadataPlan):
    def compute(self):
        assert self.K % 256 == 0
        d = self.d
        self.last_kernel = persistent_moe_prefetch[(self.grid,)](
            self.AD,
            self.BD,
            self.PS,
            d["B_scale"],
            d["topk_weights"],
            self.routes,
            self.experts,
            self.post,
            self.C,
            self.K,
            self.N,
            self.V,
            *self.PS.stride(),
            self.meta["top_k"],
            self.meta["mul_routed_weight"],
            self.bm,
            self.bn,
            self.grid,
            self.group,
            num_warps=self.warps,
            num_stages=self.stages,
            **self.options,
        )
        return self.C

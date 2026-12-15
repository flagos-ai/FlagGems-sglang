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

"""TME weight staging to bypass ordinary thread shared stores; raw gathered A."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from .moe_candidate import Plan as BasePlan


@triton.jit
def persistent_moe_tme(
    A,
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
    TLE: tl.constexpr,
    GROUP: tl.constexpr = 1,
):
    active = tl.load(POST)
    nm = tl.cdiv(active, BM)
    nn: tl.constexpr = tl.cdiv(N, BN)
    if TLE:
        sa = tle.gpu.alloc((BM, 128), tl.float8e4nv)
        sb = tle.gpu.alloc((BN, 128), tl.float8e4nv)
        ready = tle.gpu.alloc_barrier(expect_bytes=BN * 128)
    for job in range(tl.program_id(0), nm * nn, GRID):
        group = job // (GROUP * nn)
        first = group * GROUP
        gm = tl.minimum(nm - first, GROUP)
        pm = first + job % (GROUP * nn) % gm
        pn = job % (GROUP * nn) // gm
        r = tl.load(ROUTES + pm * BM + tl.arange(0, BM))
        e = tl.load(EXPERTS + pm)
        ar = r // TK
        n = pn * BN + tl.arange(0, BN)
        k = tl.arange(0, 128)
        acc = tl.zeros((BM, BN), tl.float32)
        for kb in range(K // 128):
            tle.gpu.copy(
                BD, sb, (BN, 128), (e * N + pn * BN, kb * 128), barrier=ready
            )
            a = tl.load(
                A.to(tl.pointer_type(tl.uint8))
                + ar[:, None] * K
                + kb * 128
                + k[None, :],
                r[:, None] < V,
                other=0,
            ).to(tl.float8e4nv, bitcast=True)
            if TLE:
                tl.store(tle.gpu.local_ptr(sa), a)
                tle.gpu.barrier_wait(ready, phaseIdx=kb)
                part = tle.gpu.wgmma(
                    sa, sb, tl.zeros((BM, BN), tl.float32), trans_b=True
                )
                part = tle.gpu.wgmma_wait(0, part)
            asc = tl.load(AS + ar * AS0 + kb * AS1, r < V, other=0)
            bsc = tl.load(
                BS
                + e * (N // 128) * (K // 128)
                + (n // 128) * (K // 128)
                + kb,
                n < N,
                other=0,
            )
            acc += part * (asc[:, None] * bsc[None, :])
        if ROUTED:
            rw = tl.load(W + r, r < V, other=0)
            acc *= rw[:, None]
        tl.store(
            C + r[:, None] * N + n[None, :],
            acc.to(tl.bfloat16),
            (r[:, None] < V) & (n[None, :] < N),
        )


class Plan(BasePlan):
    def __init__(self, *args, **kwargs):
        kwargs["tle"] = True
        super().__init__(*args, **kwargs)
        self.BD = TensorDescriptor.from_tensor(
            self.d["B"].view(self.E * self.N, self.K), [self.bn, 128]
        )

    def compute(self):
        assert self.K % 256 == 0
        d = self.d
        self.last_kernel = persistent_moe_tme[(self.grid,)](
            d["A"],
            self.BD,
            d["A_scale"],
            d["B_scale"],
            d["topk_weights"],
            self.routes,
            self.experts,
            self.post,
            self.C,
            self.K,
            self.N,
            self.V,
            *d["A_scale"].stride(),
            self.meta["top_k"],
            self.meta["mul_routed_weight"],
            self.bm,
            self.bn,
            self.grid,
            True,
            self.group,
            num_warps=self.warps,
            num_stages=self.stages,
            **self.options,
        )
        return self.C

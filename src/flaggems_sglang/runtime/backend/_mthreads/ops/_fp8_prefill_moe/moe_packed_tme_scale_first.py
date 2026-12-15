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

"""Graph-safe packed FP8 activations, unchanged scale bits, TME on both operands.

The pack JIT is adapted from the existing a349 microbenchmark. Routed weights
are applied after the complete FP32 K sum, never folded into input scales.
"""

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from .moe_tme import Plan as TMEPlan
from .pack_activations import pack_activations


@triton.jit
def persistent_moe_tme_ab_scale_first(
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
        ready_a = tle.gpu.alloc_barrier(expect_bytes=BM * 128)
    for job in range(tl.program_id(0), nm * nn, GRID):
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
            tle.gpu.copy(
                AD, sa, (BM, 128), (pm * BM, kb * 128), barrier=ready_a
            )
            tle.gpu.copy(
                BD, sb, (BN, 128), (e * N + pn * BN, kb * 128), barrier=ready
            )
            if TLE:
                tle.gpu.barrier_wait(ready_a, phaseIdx=kb)
                tle.gpu.barrier_wait(ready, phaseIdx=kb)
                part = tle.gpu.wgmma(
                    sa, sb, tl.zeros((BM, BN), tl.float32), trans_b=True
                )
                part = tle.gpu.wgmma_wait(0, part)
            acc += part * (asc[:, None] * bsc[None, :])
        if ROUTED:
            rw = tl.load(W + r, r < V, other=0)
            acc *= rw[:, None]
        tl.store(
            C + r[:, None] * N + n[None, :],
            acc.to(tl.bfloat16),
            (r[:, None] < V) & (n[None, :] < N),
        )


class Plan(TMEPlan):
    def __init__(self, *args, column_scales=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.PM = self.routes.numel()
        self.PA = torch.empty(
            (self.PM, self.K),
            device=self.d["A"].device,
            dtype=self.d["A"].dtype,
        )
        self.PS = (
            torch.empty(
                (self.K // 128, self.PM),
                device=self.PA.device,
                dtype=torch.float32,
            ).T
            if column_scales
            else torch.empty(
                (self.PM, self.K // 128),
                device=self.PA.device,
                dtype=torch.float32,
            )
        )
        self.skip = torch.zeros((1,), device=self.PA.device, dtype=torch.int32)
        self.AD = TensorDescriptor.from_tensor(self.PA, [self.bm, 128])

    def pack(self):
        d = self.d
        pack_activations[(240,)](
            d["A"].view(torch.uint8),
            d["A_scale"],
            d["topk_weights"],
            self.routes,
            self.routes,
            self.post,
            self.skip,
            self.PA.view(torch.uint8),
            self.PS,
            self.PM,
            self.V,
            *self.PS.stride(),
            self.K,
            self.meta["top_k"],
            *d["A_scale"].stride(),
            False,
            240,
            num_warps=4,
        )

    def compute(self):
        assert self.K % 256 == 0
        d = self.d
        self.last_kernel = persistent_moe_tme_ab_scale_first[(self.grid,)](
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
            True,
            self.group,
            num_warps=self.warps,
            num_stages=self.stages,
            **self.options,
        )
        return self.C

    def __call__(self):
        self.metadata()
        self.pack()
        self.clear()
        return self.compute()

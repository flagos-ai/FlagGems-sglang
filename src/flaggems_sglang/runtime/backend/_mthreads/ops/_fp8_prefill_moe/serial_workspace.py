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

"""Caller-owned scratch for sequential MoE layers in one Graph execution slot.

Keep the workspace and Plans alive for their Graphs. Concurrent invocations
use separate workspaces. Inputs/weights and framework-owned C are not shared
or rebound here. Bind outside capture, after constructing the normal Plan.
"""

import torch
from triton.tools.tensor_descriptor import TensorDescriptor


class SerialWorkspace:

    def __init__(self, tokens, recipes, device, experts=36):
        self.max_routes = int(tokens) * 8
        self.experts_count = experts
        self.max_bm = max((x["bm"] for x in recipes))
        self.min_bm = min((x["bm"] for x in recipes))
        self.capacity = (
            (self.max_routes + experts * (self.max_bm - 1) + self.max_bm - 1)
            // self.max_bm
            * self.max_bm
        )
        self.counts = torch.empty(64, dtype=torch.int32, device=device)
        self.offsets = torch.empty_like(self.counts)
        self.cursor = torch.empty_like(self.counts)
        self.routes = torch.empty(
            self.capacity, dtype=torch.int32, device=device
        )
        self.expert_ids = torch.empty(
            (self.capacity + self.min_bm - 1) // self.min_bm,
            dtype=torch.int32,
            device=device,
        )
        self.post = torch.empty(1, dtype=torch.int32, device=device)
        self.skip = torch.zeros_like(self.post)
        packed = any(
            (
                x["family"]
                in (
                    "packed",
                    "packed_fusedmeta",
                    "packed_prefetch",
                    "packed_pipeline",
                )
                for x in recipes
            )
        )
        self.packed = (
            torch.empty(
                self.capacity * 4096, dtype=torch.float8_e4m3fn, device=device
            )
            if packed
            else None
        )
        self.partial_histogram = (
            torch.empty(
                ((self.max_routes + 1023) // 1024, 64),
                dtype=torch.int32,
                device=device,
            )
            if any(
                (
                    x["family"]
                    in (
                        "packed_fusedmeta",
                        "packed_prefetch",
                        "packed_pipeline",
                    )
                    for x in recipes
                )
            )
            else None
        )
        self.scales = (
            torch.empty(self.capacity * 32, dtype=torch.float32, device=device)
            if packed
            else None
        )

    def bind(self, plan):
        cap = plan.routes.numel()
        tiles = cap // plan.bm
        if (
            plan.V > self.max_routes
            or cap > self.capacity
            or tiles > self.expert_ids.numel()
            or plan.E != self.experts_count
        ):
            raise ValueError(
                "Plan exceeds the explicitly allocated workspace capacity"
            )
        if plan.d["A"].device != self.routes.device:
            raise ValueError("Plan and workspace devices differ")
        packed = hasattr(plan, "PA")
        if packed and (
            self.packed is None
            or self.scales is None
            or cap * plan.K > self.packed.numel()
            or cap * (plan.K // 128) > self.scales.numel()
        ):
            raise ValueError("Packed storage was not allocated for this Plan")
        histogram = hasattr(plan, "partial_histogram")
        if histogram and (
            self.partial_histogram is None
            or plan.histogram_shards > self.partial_histogram.shape[0]
        ):
            raise ValueError(
                "Partial histogram workspace was not allocated for this Plan"
            )

        plan.counts = self.counts
        plan.offsets = self.offsets
        plan.cursor = self.cursor
        plan.routes = self.routes[:cap]
        plan.experts = self.expert_ids[:tiles]
        plan.post = self.post
        if packed:
            column_major = plan.PS.stride(0) == 1
            plan.PM = cap
            plan.PA = self.packed[: cap * plan.K].view(cap, plan.K)
            flat = self.scales[: cap * (plan.K // 128)]
            plan.PS = (
                flat.view(plan.K // 128, cap).T
                if column_major
                else flat.view(cap, plan.K // 128)
            )
            plan.skip = self.skip
            plan.AD = TensorDescriptor.from_tensor(plan.PA, [plan.bm, 128])
        if histogram:
            plan.partial_histogram = self.partial_histogram[
                : plan.histogram_shards
            ]
        plan._serial_workspace_owner = self
        return plan

    @property
    def allocated_bytes(self):
        return sum(
            (
                x.numel() * x.element_size()
                for x in vars(self).values()
                if isinstance(x, torch.Tensor)
            )
        )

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

"""Preserve the original expert reduction groups across physical replica placement."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class OrderedRoutePlan:
    source_rows: torch.Tensor
    physical_ids: torch.Tensor
    weights: torch.Tensor
    return_rows: torch.Tensor
    logical_owners: torch.Tensor
    ranks_per_node: int


def plan_ordered_routes(
    ids, weights, physical_to_logical, num_logical_experts, ranks_per_node
):
    """Keep a logical owner's slots together if one physical rank can compute them.

    When one original BF16 partial would span physical ranks, return one weighted
    row per slot and build that partial at the source in original slot order.
    The position of a replica in the physical world never determines rounding.
    """
    world = 2 * ranks_per_node
    logical_per_rank, logical_tail = divmod(num_logical_experts, world)
    physical_per_rank, physical_tail = divmod(
        physical_to_logical.numel(), world
    )
    if (
        min(logical_per_rank, physical_per_rank) < 1
        or logical_tail
        or physical_tail
    ):
        raise ValueError(
            "Ordered HT requires equal-size owner ranges in each numbering"
        )
    if (
        ids.ndim != 2
        or ids.shape != weights.shape
        or physical_to_logical.ndim != 1
    ):
        raise ValueError("Invalid HT route or placement shape")
    cap = physical_to_logical.numel()
    live = (ids >= 0) & (ids < cap)
    logical = physical_to_logical[ids.clamp(0, cap - 1).long()]
    live = live & (logical >= 0) & (logical < num_logical_experts)
    owner = logical.div(logical_per_rank, rounding_mode="floor")
    owner = torch.where(live, owner, -1).to(torch.int32)
    physical_owner = ids.div(physical_per_rank, rounding_mode="floor")
    same = (owner[:, :, None] == owner[:, None, :]) & live[:, None, :]
    different_rank = physical_owner[:, :, None] != physical_owner[:, None, :]
    split = (same & different_rank).any(dim=2)
    slots = torch.arange(ids.shape[1], device=ids.device)
    has_earlier = (same & (slots[None, :] < slots[:, None])).any(dim=2)
    rows, first = (live & (split | ~has_earlier)).nonzero(as_tuple=True)
    selected = same[rows, first] & (
        ~split[rows, first, None] | (slots[None, :] == first[:, None])
    )
    local_ids = torch.where(selected, ids[rows], -1)
    local_weights = torch.where(selected, weights[rows], 0)
    lookup = torch.full_like(ids, -1, dtype=torch.int32)
    lookup[rows, first] = torch.arange(
        rows.numel(), device=ids.device, dtype=torch.int32
    )
    return OrderedRoutePlan(
        rows,
        local_ids,
        local_weights,
        lookup.contiguous(),
        owner.contiguous(),
        ranks_per_node,
    )


@triton.jit
def _ordered_fold(
    values,
    lookup,
    owners,
    out,
    hidden: tl.constexpr,
    k: tl.constexpr,
    ranks: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    total = tl.full((block,), 0, tl.float32)
    for node in tl.static_range(2):
        node_sum = tl.full((block,), 0, tl.float32)
        for lane in tl.static_range(ranks):
            partial = tl.full((block,), 0, tl.float32)
            for slot in tl.static_range(k):
                idx = tl.load(lookup + row * k + slot)
                owner = tl.load(owners + row * k + slot)
                active = (idx >= 0) & (owner == node * ranks + lane)
                value = tl.load(
                    values + tl.maximum(idx, 0) * hidden + col,
                    active & (col < hidden),
                    other=0,
                )
                partial += value.to(tl.float32)
            node_sum += partial.to(tl.bfloat16).to(tl.float32)
        total += node_sum
    tl.store(out + row * hidden + col, total, col < hidden)


def fold_ordered_routes(values, plan):
    """Recover each logical rank's BF16 partial, then fold the two FP32 node sums."""
    if (
        values.dtype != torch.bfloat16
        or values.ndim != 2
        or values.size(0) != plan.source_rows.numel()
    ):
        raise ValueError(
            "Expected one BF16 expert result per dispatched route group"
        )
    rows, k = plan.return_rows.shape
    hidden = values.size(1)
    if values.numel() == 0:
        return values.new_zeros((rows, hidden))
    output = values.new_empty((rows, hidden))
    if rows and hidden:
        _ordered_fold[(rows, triton.cdiv(hidden, 256))](
            values.contiguous(),
            plan.return_rows,
            plan.logical_owners,
            output,
            hidden,
            k,
            plan.ranks_per_node,
            256,
            enable_fp_fusion=False,
        )
    return output

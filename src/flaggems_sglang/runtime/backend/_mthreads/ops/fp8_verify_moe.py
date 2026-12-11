# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-side route compaction and FP8 projection for MP31 verification."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

__all__ = ["compact_fp8_verify_moe_routing", "fp8_verify_moe_projection"]

BLOCK_K = 128
BLOCK_N = 64
NUM_WARPS = 4
CTAS_PER_MP = 8
MAX_TILE_CAPACITY = 512


@triton.jit
def _compact_routing(
    sorted_ids,
    expert_ids,
    padded_rows,
    compact_routes,
    compact_experts,
    compact_post,
    CAPACITY: tl.constexpr,
    BLOCK_M: tl.constexpr,
    VEC: tl.constexpr,
):
    tiles = tl.arange(0, VEC)
    lanes = tl.arange(0, BLOCK_M)
    post = tl.load(padded_rows)
    experts = tl.load(
        expert_ids + tiles, (tiles < CAPACITY) & (tiles * BLOCK_M < post), -1
    )
    active = experts >= 0
    out_tile = tl.cumsum(active.to(tl.int32)) - 1
    routes = tl.load(
        sorted_ids + tiles[:, None] * BLOCK_M + lanes[None, :],
        active[:, None],
        0,
    )
    tl.store(
        compact_routes + out_tile[:, None] * BLOCK_M + lanes[None, :],
        routes,
        active[:, None],
    )
    tl.store(compact_experts + out_tile, experts, active)
    tl.store(compact_post, tl.sum(active.to(tl.int32), 0) * BLOCK_M)


@triton.jit
def _clear_inactive(
    topk_ids,
    out,
    ROUTES: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    ids = tl.load(topk_ids + rows, rows < ROUTES, 0)
    tl.store(
        out + rows[:, None] * WIDTH + cols[None, :],
        0,
        (ids[:, None] < 0) & (cols[None, :] < WIDTH),
    )


def compact_fp8_verify_moe_routing(
    sorted_ids, expert_ids, padded_rows, block_m
):
    """Compact the valid tiles of a caller-owned aligned routing table.

    The inputs are contiguous int32 device tensors. Nonnegative expert IDs are
    local, and negative IDs mark skipped tiles. The aligned route IDs use
    the number of unpadded routes as their padding sentinel. The caller can
    reuse the returned routing for Gate/Up and Down of the same sequence.
    """
    capacity = expert_ids.numel()
    if block_m != 16 or not 0 < capacity <= MAX_TILE_CAPACITY:
        raise ValueError(
            "Verify MoE requires 16-row tiles and at most 512 tiles"
        )
    routes = torch.empty_like(sorted_ids)
    experts = torch.empty_like(expert_ids)
    post = torch.empty_like(padded_rows)
    _compact_routing[(1,)](
        sorted_ids,
        expert_ids,
        padded_rows,
        routes,
        experts,
        post,
        capacity,
        block_m,
        triton.next_power_of_2(capacity),
    )
    return routes, experts, post


@lru_cache
def _mp_count(device):
    return torch.musa.get_device_properties(device).multi_processor_count


def fp8_verify_moe_projection(
    activation,
    weights,
    activation_scales,
    weight_scales,
    out,
    topk_ids,
    topk_weights,
    routing,
    block_m,
    *,
    multiply_route_weight,
    block_n=BLOCK_N,
):
    """Project FP8 local routes into a caller-owned contiguous BF16 buffer.

    Gate/Up reads one row per token and writes the live routes. Down reads
    one row per route, applies its FP32 routing weight, and zeros remote
    routes. Weights and activations use group-128 FP32 scales. The compact
    routing must belong to this call's local expert assignments.
    """
    from ._fp8_prefill_moe.moe_tme import persistent_moe_tme

    if block_m != 16 or block_n != BLOCK_N:
        raise ValueError("Verify MoE requires 16 by 64 projection tiles")

    routes, experts, post = routing
    width, depth = weights.shape[1:]
    route_count, top_k = topk_ids.numel(), topk_ids.shape[1]
    if depth % BLOCK_K or width % BLOCK_K or route_count * width > 2**31:
        raise ValueError("Unsupported Verify MoE projection geometry")
    if multiply_route_weight:
        _clear_inactive[
            (triton.cdiv(route_count, 4), triton.cdiv(width, 1024))
        ](
            topk_ids,
            out,
            route_count,
            width,
            4,
            1024,
        )
    descriptor = TensorDescriptor.from_tensor(
        weights.view(-1, depth), [block_n, BLOCK_K]
    )
    grid = min(
        CTAS_PER_MP * _mp_count(activation.device),
        experts.numel() * (width // block_n),
    )
    return persistent_moe_tme[(grid,)](
        activation,
        descriptor,
        activation_scales,
        weight_scales,
        topk_weights,
        routes,
        experts,
        post,
        out,
        depth,
        width,
        route_count,
        *activation_scales.stride(),
        1 if multiply_route_weight else top_k,
        multiply_route_weight,
        block_m,
        block_n,
        grid,
        True,
        1,
        num_warps=NUM_WARPS,
        num_stages=1,
        tme_issue_warp=True,
    )

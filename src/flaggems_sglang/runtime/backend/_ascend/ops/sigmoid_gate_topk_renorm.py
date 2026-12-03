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

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _sigmoid_gate_topk_renorm_kernel(
    logits,
    bias,
    routed_w,
    indices,
    shared_w,
    M,
    logits_stride_m,
    logits_stride_g,
    bias_stride,
    route_scale,
    global_scale,
    route_scale_stride_m,
    global_scale_stride_m,
    N: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    ROUTE_SCALE_IS_TENSOR: tl.constexpr,
    ROUTE_SCALE_IS_ROW: tl.constexpr,
    GLOBAL_SCALE_IS_TENSOR: tl.constexpr,
    GLOBAL_SCALE_IS_ROW: tl.constexpr,
):
    # Each program handles ROWS consecutive rows of the (M, G) logits matrix
    # as a (ROWS, BLOCK_N) tile. One row per CTA made CTA dispatch the
    # dominant cost on 910B4 at large M (0.387 ms at M=4096); re-batching
    # rows into <= 4096-lane tiles cut that to ~0.09 ms.
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < M

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    live = rmask[:, None] & mask_n[None, :]

    row_base = rows.to(tl.int64) * logits_stride_m
    routed_logits = tl.load(
        logits + row_base[:, None] + offs_n[None, :] * logits_stride_g,
        mask=live,
        other=0.0,
    ).to(tl.float32)
    bias_f = tl.load(
        bias + offs_n * bias_stride,
        mask=mask_n,
        other=0.0,
    ).to(tl.float32)

    sig = tl.sigmoid(routed_logits)
    scores = tl.where(live, sig + bias_f[None, :], -float("inf"))

    offs_k = tl.arange(0, BLOCK_K)
    topk_probs = tl.zeros((ROWS, BLOCK_K), dtype=tl.float32)
    topk_idx = tl.zeros((ROWS, BLOCK_K), dtype=tl.int32)

    # Deterministic descending Top-k. Equal scores pick the smaller index; this
    # may differ from torch.topk only on exact ties.
    for slot in tl.static_range(0, K):
        best = tl.max(scores, axis=1)
        cand = tl.where(scores == best[:, None], offs_n[None, :], BLOCK_N)
        best_idx = tl.min(cand, axis=1)
        hit = offs_n[None, :] == best_idx[:, None]
        picked = tl.sum(tl.where(hit, sig, 0.0), axis=1)
        topk_probs = tl.where(
            offs_k[None, :] == slot, picked[:, None], topk_probs
        )
        topk_idx = tl.where(
            offs_k[None, :] == slot, best_idx[:, None].to(tl.int32), topk_idx
        )
        scores = tl.where(hit, -float("inf"), scores)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    slive = rmask[:, None] & mask_s[None, :]
    shared_logits = tl.load(
        logits + row_base[:, None] + (N + offs_s)[None, :] * logits_stride_g,
        mask=slive,
        other=0.0,
    ).to(tl.float32)
    shared_probs = tl.where(slive, tl.sigmoid(shared_logits), 0.0)

    denom = tl.sum(topk_probs, axis=1) + tl.sum(shared_probs, axis=1)

    if ROUTE_SCALE_IS_TENSOR:
        if ROUTE_SCALE_IS_ROW:
            route_scale_f = tl.load(
                route_scale + rows * route_scale_stride_m,
                mask=rmask,
                other=0.0,
            ).to(tl.float32)
        else:
            route_scale_f = tl.load(route_scale).to(tl.float32)
    else:
        route_scale_f = route_scale

    if GLOBAL_SCALE_IS_TENSOR:
        if GLOBAL_SCALE_IS_ROW:
            global_scale_f = tl.load(
                global_scale + rows * global_scale_stride_m,
                mask=rmask,
                other=0.0,
            ).to(tl.float32)
        else:
            global_scale_f = tl.load(global_scale).to(tl.float32)
    else:
        global_scale_f = global_scale

    # Promote the scale to a (ROWS,) vector so scalar and per-row scales share
    # one code path.
    scale = route_scale_f * global_scale_f + tl.zeros(
        (ROWS,), dtype=tl.float32
    )
    routed_out = topk_probs / denom[:, None] * scale[:, None]
    shared_out = shared_probs / denom[:, None] * scale[:, None]

    out_k = rows.to(tl.int64)[:, None] * K + offs_k[None, :]
    omask_k = rmask[:, None] & (offs_k[None, :] < K)
    tl.store(
        routed_w + out_k,
        routed_out.to(routed_w.dtype.element_ty),
        mask=omask_k,
    )
    tl.store(indices + out_k, topk_idx, mask=omask_k)
    out_s = rows.to(tl.int64)[:, None] * S + offs_s[None, :]
    tl.store(
        shared_w + out_s,
        shared_out.to(shared_w.dtype.element_ty),
        mask=slive,
    )


def _pow2_at_least_1(x):
    x = int(x)
    if x <= 1:
        return 1
    return triton.next_power_of_2(x)


def _rows_per_block(m, block_n):
    """Pick the (ROWS, BLOCK_N) tile height.

    Keep the tile at or under ~4096 lanes: 8192-lane tiles overflow Ascend UB
    once the top-k temporaries are counted, and measured sweeps on 910B4 put
    the sweet spot at 2048-4096 lanes anyway (M=4096/N=128: ROWS=32 is ~4x
    faster than ROWS=1). The ceil(M/32) term keeps at least ~32 CTAs in
    flight for small M, where oversized tiles just waste masked lanes.
    """
    cap = max(1, 4096 // int(block_n))
    rows = min(cap, max(1, -(-int(m) // 32)))
    return _pow2_at_least_1(rows)


def _num_warps(rows, block_n):
    lanes = rows * block_n
    if lanes >= 2048:
        return 8
    return 4


def _row_stride_or_zero(x):
    if torch.is_tensor(x) and x.dim() > 0:
        return x.stride(0)
    return 0


def _is_row_tensor(x):
    return torch.is_tensor(x) and x.numel() > 1


def sigmoid_gate_topk_renorm(
    logits, k, n_shared_experts, route_scale, global_scale, bias
):
    M, G = logits.shape
    K = int(k)
    S = int(n_shared_experts)
    N = G - S

    routed_w = torch.empty((M, K), device=logits.device, dtype=logits.dtype)
    indices = torch.empty((M, K), device=logits.device, dtype=torch.int32)
    shared_w = torch.empty((M, S), device=logits.device, dtype=logits.dtype)

    if M == 0:
        return routed_w, indices, shared_w

    block_n = _pow2_at_least_1(N)
    block_k = _pow2_at_least_1(K)
    block_s = _pow2_at_least_1(max(S, 1))
    rows = _rows_per_block(M, block_n)

    _sigmoid_gate_topk_renorm_kernel[((M + rows - 1) // rows,)](
        logits,
        bias,
        routed_w,
        indices,
        shared_w,
        M,
        logits.stride(0),
        logits.stride(1),
        bias.stride(0),
        route_scale,
        global_scale,
        _row_stride_or_zero(route_scale),
        _row_stride_or_zero(global_scale),
        N,
        S,
        K,
        ROWS=rows,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_S=block_s,
        ROUTE_SCALE_IS_TENSOR=torch.is_tensor(route_scale),
        ROUTE_SCALE_IS_ROW=_is_row_tensor(route_scale),
        GLOBAL_SCALE_IS_TENSOR=torch.is_tensor(global_scale),
        GLOBAL_SCALE_IS_ROW=_is_row_tensor(global_scale),
        num_warps=_num_warps(rows, block_n),
    )

    return routed_w, indices, shared_w


__all__ = ["sigmoid_gate_topk_renorm"]

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.moe_fused_mul_sum import moe_fused_mul_sum as _generic


@lru_cache(maxsize=None)
def _is_c588(index):
    return "C588" in torch.cuda.get_device_name(index)


@triton.jit
def _weighted_sum(X, W, Y, K: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    accum = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(K):
        weight = tl.load(W + row * K + k).to(tl.float32)
        value = tl.load(X + (row * K + k) * H + col).to(tl.float32)
        accum += weight * value
    tl.store(Y + row * H + col, accum)


def moe_fused_mul_sum(
    inputs,
    topk_weights,
    topk_ids=None,
    expert_map=None,
    routed_scaling_factor=None,
    is_ep=False,
):
    rows, top_k, hidden = inputs.shape
    if (
        top_k == 8
        and hidden == 4096
        and 0 < rows <= 4096
        and expert_map is None
        and not is_ep
        and topk_ids is None
        and routed_scaling_factor is None
        and inputs.dtype == torch.bfloat16
        and topk_weights.dtype == torch.bfloat16
        and inputs.is_cuda
        and inputs.device == topk_weights.device
        and topk_weights.shape == (rows, top_k)
        and inputs.is_contiguous()
        and topk_weights.is_contiguous()
        and _is_c588(inputs.device.index)
    ):
        out = inputs.new_empty((rows, hidden))
        _weighted_sum[(rows, hidden // 256)](
            inputs, topk_weights, out, top_k, hidden, 256, num_warps=4
        )
        return out
    return _generic(
        inputs,
        topk_weights,
        topk_ids,
        expert_map,
        routed_scaling_factor,
        is_ep,
    )


__all__ = ["moe_fused_mul_sum"]

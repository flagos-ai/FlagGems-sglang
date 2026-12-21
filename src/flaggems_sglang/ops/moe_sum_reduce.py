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

from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)


@triton.jit
def _moe_sum_reduce_kernel(
    input_ptr,
    output_ptr,
    num_tokens: tl.constexpr,
    top_k: tl.constexpr,
    hidden_dim: tl.constexpr,
    input_stride_token,
    input_stride_topk,
    input_stride_hidden,
    output_stride_token,
    output_stride_hidden,
    routed_scaling_factor,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offsets_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offsets_m[:, None] < num_tokens) & (
        offsets_n[None, :] < hidden_dim
    )
    input_offsets = (
        offsets_m[:, None] * input_stride_token
        + offsets_n[None, :] * input_stride_hidden
    )
    reduced = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for topk_index in range(0, top_k):
        values = tl.load(
            input_ptr + input_offsets + topk_index * input_stride_topk,
            mask=mask,
            other=0.0,
        )
        reduced += values.to(tl.float32)
    reduced *= routed_scaling_factor
    output_offsets = (
        offsets_m[:, None] * output_stride_token
        + offsets_n[None, :] * output_stride_hidden
    )
    tl.store(output_ptr + output_offsets, reduced, mask=mask)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "input_stride_token",
        "output_stride_token",
    ]
)
def _moe_sum_reduce_large_kernel(
    input_ptr,
    output_ptr,
    num_tokens,
    input_stride_token,
    input_stride_topk,
    input_stride_hidden,
    output_stride_token,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    HIDDEN_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = h_offs < HIDDEN_DIM
    base = input_ptr + tok * input_stride_token + h_offs * input_stride_hidden
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(0, TOP_K):
        vals = tl.load(base + k * input_stride_topk, mask=mask, other=0.0).to(
            tl.float32
        )
        acc += vals
    acc *= routed_scaling_factor
    tl.store(
        output_ptr + tok * output_stride_token + h_offs,
        acc.to(output_ptr.dtype.element_ty),
        mask=mask,
    )


def moe_sum_reduce(
    input: torch.Tensor,
    routed_scaling_factor: float,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum expert axis in FP32 and optionally fill a caller-owned output."""
    num_tokens, top_k, hidden_dim = input.shape
    if output is not None and (
        output.shape != (num_tokens, hidden_dim)
        or output.dtype != input.dtype
        or output.device != input.device
    ):
        raise ValueError(
            "moe_sum_reduce requires a matching [tokens, hidden] output"
        )
    if output is None:
        output = torch.empty(
            (num_tokens, hidden_dim), dtype=input.dtype, device=input.device
        )
    if num_tokens == 0 or hidden_dim == 0:
        return output
    if num_tokens >= 1024 and input.stride(2) == 1 and output.stride(1) == 1:
        if input.device.type == "musa":
            block_n = min(256, triton.next_power_of_2(hidden_dim))
            num_warps = 2
            extra = musa_lowering_options(input.device, fp32_vector_width=4)
        else:
            block_n = min(1024, triton.next_power_of_2(hidden_dim))
            num_warps = 4
            extra = {}
        _moe_sum_reduce_large_kernel[
            (num_tokens, triton.cdiv(hidden_dim, block_n))
        ](
            input,
            output,
            num_tokens,
            input.stride(0),
            input.stride(1),
            input.stride(2),
            output.stride(0),
            float(routed_scaling_factor),
            TOP_K=top_k,
            HIDDEN_DIM=hidden_dim,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=1,
            **extra,
        )
        return output
    if num_tokens <= 64:
        block_m, block_n, num_warps = 2, 512, 4
    else:
        block_m, block_n, num_warps = 1, 2048, 2
    block_n = min(block_n, triton.next_power_of_2(hidden_dim))
    _moe_sum_reduce_kernel[
        (triton.cdiv(num_tokens, block_m), triton.cdiv(hidden_dim, block_n))
    ](
        input,
        output,
        num_tokens,
        top_k,
        hidden_dim,
        *input.stride(),
        *output.stride(),
        routed_scaling_factor,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=1,
    )
    return output


__all__ = ["moe_sum_reduce"]

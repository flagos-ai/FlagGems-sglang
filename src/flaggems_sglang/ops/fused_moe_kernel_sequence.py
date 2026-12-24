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

"""fused_moe_kernel_sequence — Triton unquantized BF16 SiLU gated MoE.

ABI: SGLang v0.5.11 _fused_moe_kernel_sequence, E256/H2048/I128/topk8.

topk_ids may be:
  - float32 router scores in [0, 1):
      expert_id = floor(clamp(score, 0, 1) * num_experts)
  - integer expert ids passed through directly.

Expert id folding runs on the CPU to avoid device-side float→int cast
bugs on some NPU runtimes (Ascend returns garbage for float→long on
device; tiny M×topk tensor so CPU overhead is negligible).

Block sizes are chosen to satisfy the Ascend NPU coreDim constraint:
  BLOCK_I * BLOCK_K * sizeof(bf16) < 65536
  BLOCK_H * I      * sizeof(bf16) < 65536
so the same code path is correct on all backends.

sorted_token_ids / expert_ids / num_tokens_post_padded / config /
down_config / down_moe_use_tma are part of the calling convention but
are not consumed here (they are pre-computed by a separate kernel in the
full SGLang pipeline).
"""

import torch
import triton
import triton.language as tl


def _expert_ids(topk_ids, num_experts):
    """Derive integer expert ids on CPU."""
    dev = topk_ids.device
    cpu = topk_ids.detach().to("cpu")
    if not cpu.is_floating_point():
        ids = cpu.long().clamp(0, num_experts - 1)
    else:
        ids = (
            (cpu.float().clamp(0.0, 1.0) * num_experts)
            .long()
            .clamp(0, num_experts - 1)
        )
    return ids.to(dev)


# ---------------------------------------------------------------------------
# Kernel 1: gate/up projection + SiLU
# ---------------------------------------------------------------------------


@triton.jit
def _gate_up_kernel(
    x_ptr,  # hidden_states [T, H] bf16
    w1_ptr,  # w1 [E, 2I, H] bf16
    ids_ptr,  # topk_ids [T, K] int32
    gated_ptr,  # out [T*K, I] bf16
    H: tl.constexpr,
    I: tl.constexpr,
    K: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program covers one (token, expert-slot) pair × BLOCK_I neurons."""
    pi = tl.program_id(1)
    pid = tl.program_id(0)
    row = pid // K
    slot = pid % K
    expert = tl.load(ids_ptr + row * K + slot)

    offs_i = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    acc_gate = tl.zeros([BLOCK_I], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_I], dtype=tl.float32)

    gate_base = w1_ptr + (expert * 2 * I + offs_i)[:, None] * H
    up_base = w1_ptr + (expert * 2 * I + I + offs_i)[:, None] * H

    for kk in range(0, H, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + row * H + offs_k).to(tl.float32)
        gate = tl.load(gate_base + offs_k[None, :]).to(tl.float32)
        up = tl.load(up_base + offs_k[None, :]).to(tl.float32)
        acc_gate += tl.sum(gate * x[None, :], axis=1)
        acc_up += tl.sum(up * x[None, :], axis=1)

    # Round to BF16 before activation (matches oracle rounding boundary).
    acc_gate = acc_gate.to(tl.bfloat16).to(tl.float32)
    acc_up = acc_up.to(tl.bfloat16).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-acc_gate))
    gated = acc_gate * sigmoid * acc_up
    # Round activated product to BF16 before down projection.
    tl.store(gated_ptr + pid * I + offs_i, gated.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Kernel 2: down projection + routing weight accumulation
# ---------------------------------------------------------------------------


@triton.jit
def _down_kernel(
    gated_ptr,  # [T*K, I] bf16
    w2_ptr,  # [E, H, I] bf16
    ids_ptr,  # topk_ids [T, K] int32
    wt_ptr,  # topk_weights [T, K] fp32
    out_ptr,  # [T, H] bf16
    H: tl.constexpr,
    I: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program covers one token × BLOCK_H output hidden neurons."""
    row = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_i = tl.arange(0, I)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for slot in range(0, K):
        expert = tl.load(ids_ptr + row * K + slot)
        weight = tl.load(wt_ptr + row * K + slot)
        gated = tl.load(gated_ptr + (row * K + slot) * I + offs_i).to(
            tl.float32
        )
        w2 = tl.load(
            w2_ptr + (expert * H + offs_h)[:, None] * I + offs_i[None, :]
        ).to(tl.float32)
        down = tl.sum(w2 * gated[None, :], axis=1)
        # Round each routed contribution to BF16, then accumulate in FP32.
        acc += (down * weight).to(tl.bfloat16).to(tl.float32)

    tl.store(out_ptr + row * H + offs_h, acc.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def fused_moe_kernel_sequence(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    sorted_token_ids=None,
    expert_ids=None,
    num_tokens_post_padded=None,
    config=None,
    down_config=None,
    down_moe_use_tma=False,
    b1=None,
    b2=None,
    use_fp8_w8a8=False,
    use_int8_w8a8=False,
    use_int8_w8a16=False,
    use_int4_w4a16=False,
    per_channel_quant=False,
    w1_scale=None,
    w2_scale=None,
    w1_zp=None,
    w2_zp=None,
    a1_scale=None,
    a2_scale=None,
    block_shape=None,
    activation="silu",
    is_gated=True,
    no_combine=False,
    inplace=True,
    apply_router_weight_on_input=False,
    routed_scaling_factor=None,
    gemm1_alpha=None,
    gemm1_limit=None,
    filter_expert=False,
    hooks=None,
):
    del sorted_token_ids, expert_ids, num_tokens_post_padded
    del config, down_config, down_moe_use_tma
    if (
        activation != "silu"
        or not is_gated
        or use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or per_channel_quant
        or no_combine
        or apply_router_weight_on_input
        or filter_expert
        or any(
            x is not None
            for x in (
                b1,
                b2,
                w1_scale,
                w2_scale,
                w1_zp,
                w2_zp,
                a1_scale,
                a2_scale,
                block_shape,
                hooks,
                gemm1_alpha,
                gemm1_limit,
            )
        )
    ):
        raise NotImplementedError("only unquantized SiLU gated MoE is covered")

    tokens, hidden = hidden_states.shape
    inter = w1.shape[1] // 2
    top_k = topk_ids.shape[1]

    x = (
        hidden_states
        if hidden_states.is_contiguous()
        else hidden_states.contiguous()
    )
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    ids = _expert_ids(topk_ids, w1.shape[0]).to(torch.int32).contiguous()
    weights = (
        topk_weights.float().contiguous()
        if topk_weights.dtype != torch.float32
        or not topk_weights.is_contiguous()
        else topk_weights
    )

    gated = torch.empty(
        (tokens * top_k, inter), device=x.device, dtype=torch.bfloat16
    )
    direct_out = inplace and routed_scaling_factor is None
    out = (
        hidden_states
        if direct_out
        else torch.empty(
            (tokens, hidden), device=x.device, dtype=torch.bfloat16
        )
    )

    # Block sizes satisfy Ascend NPU coreDim constraint:
    #   BLOCK_I * BLOCK_K * 2 (bytes) = 8 * 256 * 2 = 4096 < 65536
    block_i = 8
    block_k = 256

    _gate_up_kernel[(tokens * top_k, triton.cdiv(inter, block_i))](
        x,
        w1c,
        ids,
        gated,
        H=hidden,
        I=inter,
        K=top_k,
        BLOCK_I=block_i,
        BLOCK_K=block_k,
        num_warps=4 if tokens <= 4 else 8,
    )

    # BLOCK_H * I * sizeof(bf16) must be < 65536.
    _preferred_block_h = 8 if tokens <= 4 else 32
    _max_block_h = 1
    while (_max_block_h * 2) * inter <= 16384:
        _max_block_h *= 2
    block_h = min(_preferred_block_h, _max_block_h)

    _down_kernel[(tokens, triton.cdiv(hidden, block_h))](
        gated,
        w2c,
        ids,
        weights,
        out,
        H=hidden,
        I=inter,
        K=top_k,
        BLOCK_H=block_h,
        num_warps=8,
    )

    if routed_scaling_factor is not None:
        out = (out.float() * routed_scaling_factor).to(out.dtype)
    if inplace:
        if not direct_out:
            hidden_states.copy_(out)
        return hidden_states
    return out


__all__ = ["fused_moe_kernel_sequence"]

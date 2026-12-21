# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Enflame GCU specialization for sglang ``act_and_mul``.

Splits ``gateup_output`` along the last dimension into gate and up halves,
applies SiLU or tanh-approximated GELU to gate, clamps both halves when
``swiglu_limit`` is set, and multiplies the activated gate with up in the
input dtype.
"""

import torch
import triton
import triton.language as tl

# GCU400 exposes 48 resident programs; cap the grid there and walk the
# (row, column-tile) space grid-stride.
_MAX_CTAS = 48
_MAX_BLOCK = 4096

# gelu_tanh(v) = v * sigmoid(v * (A + B * v^2)) is the sigmoid identity of
# 0.5 * v * (1 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3))).
_GELU_A = tl.constexpr(1.5957691216057308)
_GELU_B = tl.constexpr(0.07133681239524435)


@triton.jit
def _act_and_mul_kernel(
    x_ptr,
    out_ptr,
    d,
    n_rows,
    limit,
    IS_SILU: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nct = (d + BLOCK - 1) // BLOCK
    for tile in range(pid, n_rows * nct, nprog):
        row = tile // nct
        c0 = (tile - row * nct) * BLOCK
        offs = c0 + tl.arange(0, BLOCK)
        msk = offs < d
        rb = row.to(tl.int64) * (2 * d)
        ob = row.to(tl.int64) * d

        gate = tl.load(x_ptr + rb + offs, mask=msk, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + rb + d + offs, mask=msk, other=0.0).to(tl.float32)

        if HAS_LIMIT:
            gate = tl.minimum(gate, limit)
            up = tl.maximum(tl.minimum(up, limit), -limit)

        if IS_SILU:
            act = gate * tl.sigmoid(gate)
        else:
            t = gate * (_GELU_A + _GELU_B * gate * gate)
            act = gate * tl.sigmoid(t)

        dt = out_ptr.dtype.element_ty
        res = (act.to(dt).to(tl.float32) * up.to(dt).to(tl.float32)).to(dt)
        tl.store(out_ptr + ob + offs, res, mask=msk)


def act_and_mul(gateup_output, activation="silu", swiglu_limit=None):
    if activation == "silu":
        is_silu = True
    elif activation == "gelu":
        is_silu = False
    else:
        raise ValueError(f"Unsupported activation: {activation}")

    x = gateup_output.contiguous()
    d = x.shape[-1] // 2
    out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
    if d == 0 or x.numel() == 0:
        return out

    n_rows = x.numel() // (2 * d)
    block = min(_MAX_BLOCK, triton.next_power_of_2(d))
    nct = triton.cdiv(d, block)
    grid = (min(_MAX_CTAS, n_rows * nct),)
    _act_and_mul_kernel[grid](
        x,
        out,
        d,
        n_rows,
        0.0 if swiglu_limit is None else float(swiglu_limit),
        IS_SILU=is_silu,
        HAS_LIMIT=swiglu_limit is not None,
        BLOCK=block,
        num_warps=4 if block >= 1024 else 2,
    )
    return out


__all__ = ["act_and_mul"]

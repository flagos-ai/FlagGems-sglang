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

"""GCU backend for moe/silu_and_mul_routed."""

import torch
import triton
import triton.language as tl

# Persistent grid cap matching the GCU400 shared-processor count.
_MAX_CTAS = 48
_BLOCK = 1024


@triton.jit
def _silu_and_mul_routed_kernel(
    X,
    W,
    Y,
    M,
    N,
    S,
    N_COL_TILES,
    WEIGHT: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_tiles = M * N_COL_TILES
    offs = tl.arange(0, BLOCK)
    for tile in tl.range(pid, total_tiles, nprog):
        row = tile // N_COL_TILES
        col = (tile % N_COL_TILES) * BLOCK + offs
        mask = col < N
        base = X + row.to(tl.int64) * S
        if INTERLEAVED:
            gate = tl.load(base + 2 * col, mask=mask, other=0.0)
            up = tl.load(base + 2 * col + 1, mask=mask, other=0.0)
        else:
            gate = tl.load(base + col, mask=mask, other=0.0)
            up = tl.load(base + N + col, mask=mask, other=0.0)
        gate = gate.to(tl.float32)
        up = up.to(tl.float32)
        result = (gate * tl.sigmoid(gate)) * up
        if WEIGHT:
            weight = tl.load(W + row).to(tl.float32)
            result = result * weight
        tl.store(
            Y + row.to(tl.int64) * N + col,
            result.to(Y.dtype.element_ty),
            mask=mask,
        )


def silu_and_mul_routed(
    gateup_output,
    topk_weights=None,
    out_dtype=None,
    use_interleaved=True,
    *,
    out=None,
    autotune=True,
    compiler_tuning=True,
):
    if not isinstance(autotune, bool) or not isinstance(compiler_tuning, bool):
        raise TypeError("autotune and compiler_tuning must be bool")
    x = gateup_output
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("gateup_output must be a two-dimensional tensor")
    if x.device.type != "gcu" or x.dtype not in supported:
        raise ValueError("gateup_output must be GCU FP16, BF16, or FP32")
    m, width = x.shape
    if width % 2 or (x.numel() and x.stride(1) != 1):
        raise ValueError(
            "gateup_output needs an even width and contiguous columns"
        )
    if not isinstance(use_interleaved, bool):
        raise TypeError("use_interleaved must be bool")
    n = width // 2
    dtype = x.dtype if out_dtype is None else out_dtype
    if dtype not in supported:
        raise ValueError("out_dtype must be FP16, BF16, or FP32")
    if topk_weights is not None:
        w = topk_weights
        if (
            not isinstance(w, torch.Tensor)
            or w.shape != (m,)
            or not w.is_contiguous()
            or w.device != x.device
            or w.dtype not in supported
        ):
            raise ValueError(
                "topk_weights must be contiguous [M] on the input device"
            )
    allocated_output = out is None
    if allocated_output:
        out = torch.empty((m, n), device=x.device, dtype=dtype)
    elif (
        not isinstance(out, torch.Tensor)
        or out.shape != (m, n)
        or out.dtype != dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must have shape [M,N], requested dtype, and be contiguous"
        )
    if m and n:
        if not allocated_output:
            output_storage = out.untyped_storage().data_ptr()
            if output_storage == x.untyped_storage().data_ptr() or (
                topk_weights is not None
                and output_storage == topk_weights.untyped_storage().data_ptr()
            ):
                raise ValueError(
                    "out must not share storage with input or weights"
                )
        n_col_tiles = triton.cdiv(n, _BLOCK)
        total_tiles = m * n_col_tiles
        grid = (min(total_tiles, _MAX_CTAS),)
        weight_ptr = topk_weights if topk_weights is not None else out
        _silu_and_mul_routed_kernel[grid](
            x,
            weight_ptr,
            out,
            m,
            n,
            x.stride(0),
            n_col_tiles,
            WEIGHT=topk_weights is not None,
            INTERLEAVED=use_interleaved,
            BLOCK=_BLOCK,
            num_warps=4,
            num_stages=1,
        )
    return out


silu_and_mul = silu_and_mul_routed


__all__ = ["silu_and_mul_routed"]

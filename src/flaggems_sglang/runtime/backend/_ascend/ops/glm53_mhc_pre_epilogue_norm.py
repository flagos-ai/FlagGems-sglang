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

"""Fuse four-stream mHC pre gates, residual mix, and RMS normalization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16_as_fp32(x):
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    # Preserve Inf; keep NaN a quiet NaN even if its payload is only low bits.
    nonfinite = (bits & 0x7F800000) == 0x7F800000
    payload = (
        tl.where((bits & 0x007FFFFF) != 0, bits | 0x00400000, bits)
        & 0xFFFF0000
    )
    result = tl.where(nonfinite, payload, rounded)
    return result.to(tl.float32, bitcast=True)


@triton.jit
def _finish(
    x,
    projection,
    scale,
    base,
    norm,
    output,
    post,
    comb,
    rms_eps: tl.constexpr,
    hc_eps: tl.constexpr,
    iterations: tl.constexpr,
    norm_eps: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.arange(0, 4096)
    src = x + row * 16384 + h
    x0 = tl.load(src).to(tl.float32)
    x1 = tl.load(src + 4096).to(tl.float32)
    x2 = tl.load(src + 8192).to(tl.float32)
    x3 = tl.load(src + 12288).to(tl.float32)
    squares = (x0 * x0 + x2 * x2) + (x1 * x1 + x3 * x3)
    inv = tl.rsqrt(tl.sum(squares, 0) / 16384 + rms_eps)

    i = tl.arange(0, 4)
    a = tl.load(projection + row * 24 + i) * inv * tl.load(scale) + tl.load(
        base + i
    )
    b = tl.load(projection + row * 24 + 4 + i) * inv * tl.load(
        scale + 1
    ) + tl.load(base + 4 + i)
    pre = tl.sigmoid(a) + hc_eps
    p0 = tl.sum(tl.where(i == 0, pre, 0.0), 0)
    p1 = tl.sum(tl.where(i == 1, pre, 0.0), 0)
    p2 = tl.sum(tl.where(i == 2, pre, 0.0), 0)
    p3 = tl.sum(tl.where(i == 3, pre, 0.0), 0)
    mixed = _round_bf16_as_fp32((x0 * p0 + x2 * p2) + (x1 * p1 + x3 * p3))
    out_inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / 4096 + norm_eps)
    tl.store(output + row * 4096 + h, (mixed * out_inv) * tl.load(norm + h))
    tl.store(post + row * 4 + i, 2.0 * tl.sigmoid(b))

    ij = tl.arange(0, 16)
    logits = tl.load(projection + row * 24 + 8 + ij) * inv * tl.load(
        scale + 2
    ) + tl.load(base + 8 + ij)
    matrix = tl.reshape(logits, (4, 4))
    matrix = tl.exp(matrix - tl.max(matrix, 1)[:, None])
    matrix = matrix / tl.sum(matrix, 1)[:, None] + hc_eps
    matrix = matrix / (tl.sum(matrix, 0)[None, :] + hc_eps)
    for _ in range(iterations - 1):
        matrix = matrix / (tl.sum(matrix, 1)[:, None] + hc_eps)
        matrix = matrix / (tl.sum(matrix, 0)[None, :] + hc_eps)
    tl.store(comb + row * 16 + ij, tl.reshape(matrix, (16,)))


def glm53_mhc_pre_epilogue_norm(
    x,
    projection,
    scale,
    base,
    norm,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    """Apply gates to BF16 residual, preserving rounding before RMSNorm."""
    if x.ndim != 2 or x.shape[1] != 16384 or x.device.type != "npu":
        raise ValueError("expected four contiguous Ascend residual streams")
    rows = x.shape[0]
    if (
        projection.shape != (rows, 24)
        or scale.shape != (3,)
        or base.shape != (24,)
        or norm.shape != (4096,)
        or x.dtype != torch.bfloat16
        or norm.dtype != x.dtype
        or any(t.dtype != torch.float32 for t in (projection, scale, base))
        or any(
            t.device != x.device or not t.is_contiguous()
            for t in (x, projection, scale, base, norm)
        )
        or sinkhorn_iters < 1
    ):
        raise ValueError(
            "expected BF16 residual and norm and FP32 gate inputs"
        )
    output = x.new_empty((rows, 4096))
    post = x.new_empty((rows, 4), dtype=torch.float32)
    comb = x.new_empty((rows, 4, 4), dtype=torch.float32)
    if rows:
        with torch.npu.device(x.device):
            _finish[(rows,)](
                x,
                projection,
                scale,
                base,
                norm,
                output,
                post,
                comb,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
                norm_eps,
                enable_fp_fusion=False,
                enable_auto_bind_sub_block=False,
                multibuffer=False,
            )
    return output, post, comb


__all__ = ["glm53_mhc_pre_epilogue_norm"]

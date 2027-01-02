# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl


@triton.jit
def _rne_lowp(t, IS_BF16: tl.constexpr, IS_F16: tl.constexpr):
    """Round fp32 ``t`` to the nearest bf16/fp16 value (ties-to-even) and
    return it as fp32.

    XPU's implicit fp32->bf16/fp16 cast rounds exact ties toward zero, and the
    compiler folds a bf16 round-trip cast back to fp32 away entirely, so the
    rounding is done explicitly on the fp32 mantissa bits.  The resulting
    value is exactly representable in the target 16-bit dtype, making the
    following store an exact conversion.
    """
    if IS_BF16:
        u = t.to(tl.uint32, bitcast=True)
        lsb = (u >> 16) & 1
        u = u + 0x7FFF + lsb
        bits = (u >> 16).to(tl.uint32)
        return (bits << 16).to(tl.float32, bitcast=True)
    elif IS_F16:
        u = t.to(tl.uint32, bitcast=True)
        lsb = (u >> 13) & 1
        u = u + 0x0FFF + lsb
        u = u & 0xFFFFE000
        return u.to(tl.float32, bitcast=True)
    else:
        return t


@triton.jit
def _gemma_kernel(
    X,
    R,
    W,
    Y,
    RO,
    N: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_F16: tl.constexpr,
):
    """One row per program, walked in column chunks.

    ``s`` is rounded to the input dtype before normalization, matching the
    reference ``x = x + residual; x.float()`` semantics (the residual add is a
    BF16/FP16 add).  The chunked column loop also works around an XPU
    vectorizer bug: a full-width (2048-lane) tile with a second load plus the
    mantissa bit ops silently corrupts alternate 16-lane groups.  ``s`` is
    written to the residual buffer, then re-read for the normalized output so
    the reduction only sees values loaded from memory (the same bitcast-in-
    reduction issue is avoided).
    """
    row = tl.program_id(0)
    base = row * N
    WIDTH: tl.constexpr = 1024 if B >= 1024 else B
    NCH: tl.constexpr = (N + WIDTH - 1) // WIDTH

    acc = 0.0
    for k in tl.static_range(0, NCH):
        c = k * WIDTH + tl.arange(0, WIDTH)
        m = c < N
        x = tl.load(X + base + c, mask=m, other=0.0).to(tl.float32)
        r = tl.load(R + base + c, mask=m, other=0.0).to(tl.float32)
        # XPU ignores `other=` on masked loads; zero out-of-range lanes
        # explicitly so they do not pollute the variance reduction.
        x = tl.where(m, x, 0.0)
        r = tl.where(m, r, 0.0)
        s = _rne_lowp(x + r, IS_BF16, IS_F16)
        tl.store(RO + base + c, s, mask=m)
        acc += tl.sum(s * s, 0)

    rrms = tl.rsqrt(acc / N + EPS)
    tl.debug_barrier()
    for k in tl.static_range(0, NCH):
        c = k * WIDTH + tl.arange(0, WIDTH)
        m = c < N
        s = tl.load(RO + base + c, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
        s = tl.where(m, s, 0.0)
        w = tl.where(m, w, 0.0)
        y = _rne_lowp(s * rrms * (1.0 + w), IS_BF16, IS_F16)
        tl.store(Y + base + c, y, mask=m)


def gemma_fused_add_rmsnorm(x, residual, weight, eps):
    n = x.size(-1)
    rows = x.numel() // n
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    res = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if rows:
        if not x.is_contiguous():
            x = x.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        b = 1 << (n - 1).bit_length()
        is_bf16 = x.dtype == torch.bfloat16
        is_f16 = x.dtype == torch.float16
        _gemma_kernel[(rows,)](
            x,
            residual,
            weight,
            out,
            res,
            n,
            eps,
            b,
            is_bf16,
            is_f16,
            num_warps=4 if b <= 4096 else 8,
            num_stages=1,
        )
    return out, res


__all__ = ["gemma_fused_add_rmsnorm"]

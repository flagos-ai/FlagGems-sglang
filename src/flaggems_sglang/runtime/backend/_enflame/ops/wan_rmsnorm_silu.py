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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _silu852(value, CUDA: tl.constexpr):
    return value / (1.0 + tl.exp(-value))


@triton.jit
def _voxel(X, G, B, Out, P: tl.constexpr):
    START: tl.constexpr = P[0]
    N: tl.constexpr = P[1]
    C: tl.constexpr = P[2]
    GS: tl.constexpr = P[3]
    BS: tl.constexpr = P[4]
    SCALE: tl.constexpr = P[5]
    EPS: tl.constexpr = P[6]
    BIAS: tl.constexpr = P[7]
    BC: tl.constexpr = P[8]
    BR: tl.constexpr = P[9]
    row = START + tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    if N * C + BR * BC < 2147483648:
        offset = row[:, None] * C + col[None, :]
    else:
        offset = row[:, None].to(tl.int64) * C + col[None, :]
    if C == BC and N % BR == 0:
        x = tl.load(X + offset, cache_modifier=".cg").to(tl.float32)
    else:
        x = tl.load(X + offset, (row[:, None] < N) & (col[None, :] < C), 0).to(
            tl.float32
        )
    g = tl.load(G + col * GS, col < C, 0).to(tl.float32)
    total = tl.sum(x * x, 1)
    if EPS < 1e-18:
        norm = tl.maximum(libdevice.sqrt(total), EPS)
        y = tl.div_rn(x, norm[:, None]) * SCALE * g[None, :]
    elif EPS >= 1e-30:
        inv = tl.minimum(tl.rsqrt(total), 1.0 / EPS)
        y = x * inv[:, None] * SCALE * g[None, :]
    else:
        norm = tl.maximum(tl.sqrt(total), EPS)
        y = x / norm[:, None] * SCALE * g[None, :]
    if BIAS:
        bias = tl.load(B + col * BS, col < C, 0).to(tl.float32)
        y = y + bias[None, :]
    y = _silu852(y, P[10])
    if C == BC and N % BR == 0:
        tl.store(Out + offset, y, cache_modifier=".cs")
    else:
        tl.store(
            Out + offset,
            y,
            (row[:, None] < N) & (col[None, :] < C),
            cache_modifier=".cs",
        )


@triton.jit
def _voxel_inplace(X, G, B, P: tl.constexpr):
    START: tl.constexpr = P[0]
    N: tl.constexpr = P[1]
    C: tl.constexpr = P[2]
    GS: tl.constexpr = P[3]
    BS: tl.constexpr = P[4]
    SCALE: tl.constexpr = P[5]
    EPS: tl.constexpr = P[6]
    BIAS: tl.constexpr = P[7]
    BC: tl.constexpr = P[8]
    BR: tl.constexpr = P[9]
    row = START + tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    if N * C + BR * BC < 2147483648:
        offset = row[:, None] * C + col[None, :]
    else:
        offset = row[:, None].to(tl.int64) * C + col[None, :]
    if C == BC and N % BR == 0:
        x = tl.load(X + offset, cache_modifier=".cg").to(tl.float32)
    else:
        x = tl.load(X + offset, (row[:, None] < N) & (col[None, :] < C), 0).to(
            tl.float32
        )
    g = tl.load(G + col * GS, col < C, 0).to(tl.float32)
    total = tl.sum(x * x, 1)
    if EPS < 1e-18:
        norm = tl.maximum(libdevice.sqrt(total), EPS)
        y = tl.div_rn(x, norm[:, None]) * SCALE * g[None, :]
    elif EPS >= 1e-30:
        inv = tl.minimum(tl.rsqrt(total), 1.0 / EPS)
        y = x * inv[:, None] * SCALE * g[None, :]
    else:
        norm = tl.maximum(tl.sqrt(total), EPS)
        y = x / norm[:, None] * SCALE * g[None, :]
    if BIAS:
        bias = tl.load(B + col * BS, col < C, 0).to(tl.float32)
        y = y + bias[None, :]
    y = _silu852(y, P[10])
    if C == BC and N % BR == 0:
        tl.store(X + offset, y, cache_modifier=".cs")
    else:
        tl.store(
            X + offset,
            y,
            (row[:, None] < N) & (col[None, :] < C),
            cache_modifier=".cs",
        )


@triton.jit
def _voxel876_inplace(X, G, Q: tl.constexpr):
    P: tl.constexpr = (
        0,
        Q[0],
        Q[1],
        Q[2],
        Q[2],
        Q[3],
        Q[4],
        False,
        (1 << (Q[1] - 1).bit_length() if Q[1] > 0 else 0),
        4 if Q[1] == 128 and Q[0] >= 16384 else 1,
        Q[5],
    )
    _voxel_inplace(X, G, G, P)


@triton.jit
def _voxel876_output(X, G, Out, Q: tl.constexpr):
    P: tl.constexpr = (
        0,
        Q[0],
        Q[1],
        Q[2],
        Q[2],
        Q[3],
        Q[4],
        False,
        (1 << (Q[1] - 1).bit_length() if Q[1] > 0 else 0),
        4 if Q[1] == 128 and Q[0] >= 16384 else 1,
        Q[5],
    )
    _voxel(X, G, G, Out, P)


@triton.jit
def _bias951_ip(X, G, B, Q: tl.constexpr):
    P: tl.constexpr = (
        0,
        Q[0],
        Q[1],
        Q[2],
        Q[3],
        Q[4],
        Q[5],
        True,
        (1 << (Q[1] - 1).bit_length() if Q[1] > 0 else 0),
        4 if Q[1] == 128 and Q[0] >= 16384 else 1,
        False,
    )
    _voxel_inplace(X, G, B, P)


@triton.jit
def _bias951_out(X, G, B, Out, Q: tl.constexpr):
    P: tl.constexpr = (
        0,
        Q[0],
        Q[1],
        Q[2],
        Q[3],
        Q[4],
        Q[5],
        True,
        (1 << (Q[1] - 1).bit_length() if Q[1] > 0 else 0),
        4 if Q[1] == 128 and Q[0] >= 16384 else 1,
        False,
    )
    _voxel(X, G, B, Out, P)


def wan_rmsnorm_silu(x, gamma, bias, rms_scale, eps):
    c = x.size(1)
    n = x.numel() // c
    rows = 4 if c == 128 and n >= 16384 else 1
    dtype = (
        x.dtype
        if x.dtype == gamma.dtype
        else torch.promote_types(x.dtype, gamma.dtype)
    )
    if (
        dtype == x.dtype
        and (not torch._C._overlaps(x, gamma))
        and (bias is None or not torch._C._overlaps(x, bias))
    ):
        out = x
    else:
        out = torch.empty_strided(
            x.shape, x.stride(), dtype=dtype, device=x.device
        )
    b = gamma if bias is None else bias
    gs873 = gamma.stride(0)
    bs873 = gs873 if bias is None else b.stride(0)
    if n:
        if out is x:
            if bias is None:
                _voxel876_inplace.run(
                    x,
                    gamma,
                    (
                        n,
                        c,
                        gs873,
                        c**0.5 if rms_scale is None else rms_scale,
                        eps,
                        False,
                    ),
                    grid=((n + rows - 1) // rows,),
                    warmup=False,
                    num_warps=2 if c >= 512 and n < 4096 else 1,
                    enable_fp_fusion=True,
                    enable_reflect_ftz=False,
                )
            else:
                _bias951_ip.run(
                    x,
                    gamma,
                    b,
                    (
                        n,
                        c,
                        gs873,
                        bs873,
                        c**0.5 if rms_scale is None else rms_scale,
                        eps,
                    ),
                    grid=((n + rows - 1) // rows,),
                    warmup=False,
                    num_warps=2 if c >= 512 and n < 4096 else 1,
                    enable_fp_fusion=True,
                    enable_reflect_ftz=False,
                )
        elif bias is None:
            _voxel876_output.run(
                x,
                gamma,
                out,
                (
                    n,
                    c,
                    gs873,
                    c**0.5 if rms_scale is None else rms_scale,
                    eps,
                    False,
                ),
                grid=((n + rows - 1) // rows,),
                warmup=False,
                num_warps=2 if c >= 512 and n < 4096 else 1,
                enable_fp_fusion=True,
                enable_reflect_ftz=False,
            )
        else:
            _bias951_out.run(
                x,
                gamma,
                b,
                out,
                (
                    n,
                    c,
                    gs873,
                    bs873,
                    c**0.5 if rms_scale is None else rms_scale,
                    eps,
                ),
                grid=((n + rows - 1) // rows,),
                warmup=False,
                num_warps=2 if c >= 512 and n < 4096 else 1,
                enable_fp_fusion=True,
                enable_reflect_ftz=False,
            )
    return out


__all__ = ["wan_rmsnorm_silu"]

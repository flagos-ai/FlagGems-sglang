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

import torch
import triton
import triton.language as tl


@triton.jit
def _offset(i, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    if len(SHAPE) == 1:
        return i * STRIDES[0]
    else:
        off = tl.full(i.shape, 0, tl.int32)
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            off += i % SHAPE[dim] * STRIDES[dim]
            i = i // SHAPE[dim]
        return off


@triton.jit
def _partial(
    X,
    P,
    N,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    ar = tl.arange(0, B)
    num_tiles = tl.cdiv(N, B)
    start = (pid * num_tiles) // nprog
    end = ((pid + 1) * num_tiles) // nprog
    npairs = (end - start) // 2
    if X.dtype.element_ty == tl.float32:
        acc0 = tl.zeros((B,), dtype=tl.int32)
        acc1 = tl.zeros((B,), dtype=tl.int32)
        for i in range(0, npairs):
            t = start + 2 * i
            i0 = t * B + ar
            i1 = (t + 1) * B + ar
            o0 = _offset(i0, SHAPE, STRIDES)
            o1 = _offset(i1, SHAPE, STRIDES)
            r0 = tl.load(
                X.to(tl.pointer_type(tl.uint32)) + o0, i0 < N, other=0
            )
            r1 = tl.load(
                X.to(tl.pointer_type(tl.uint32)) + o1, i1 < N, other=0
            )
            acc0 = tl.maximum(acc0, (r0 & 0x7FFFFFFF).to(tl.int32))
            acc1 = tl.maximum(acc1, (r1 & 0x7FFFFFFF).to(tl.int32))
        if start + 2 * npairs < end:
            t = start + 2 * npairs
            idx = t * B + ar
            o = _offset(idx, SHAPE, STRIDES)
            r = tl.load(X.to(tl.pointer_type(tl.uint32)) + o, idx < N, other=0)
            acc0 = tl.maximum(acc0, (r & 0x7FFFFFFF).to(tl.int32))
        a = tl.max(tl.maximum(acc0, acc1), 0).to(tl.float32, bitcast=True)
    else:
        acc0 = tl.zeros((B,), dtype=tl.uint16)
        acc1 = tl.zeros((B,), dtype=tl.uint16)
        for i in range(0, npairs):
            t = start + 2 * i
            i0 = t * B + ar
            i1 = (t + 1) * B + ar
            o0 = _offset(i0, SHAPE, STRIDES)
            o1 = _offset(i1, SHAPE, STRIDES)
            r0 = tl.load(
                X.to(tl.pointer_type(tl.uint16)) + o0, i0 < N, other=0
            )
            r1 = tl.load(
                X.to(tl.pointer_type(tl.uint16)) + o1, i1 < N, other=0
            )
            acc0 = tl.maximum(acc0, r0 & 0x7FFF)
            acc1 = tl.maximum(acc1, r1 & 0x7FFF)
        if start + 2 * npairs < end:
            t = start + 2 * npairs
            idx = t * B + ar
            o = _offset(idx, SHAPE, STRIDES)
            r = tl.load(X.to(tl.pointer_type(tl.uint16)) + o, idx < N, other=0)
            acc0 = tl.maximum(acc0, r & 0x7FFF)
        m16 = tl.max(tl.maximum(acc0, acc1), 0)
        if X.dtype.element_ty == tl.bfloat16:
            a = (m16.to(tl.int32) << 16).to(tl.float32, bitcast=True)
        else:
            a = m16.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    tl.store(P + pid, a.to(tl.int32, bitcast=True))


@triton.jit
def _quant(
    X,
    Q,
    S,
    N,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    s = tl.load(S)
    pre = tl.where((s > 0.0) & (s < 1e-30), 18446744073709551616.0, 1.0)
    inv = 1.0 / (s * pre)
    IS_FP32: tl.constexpr = X.dtype.element_ty == tl.float32
    ar = tl.arange(0, B)
    num_tiles = tl.cdiv(N, B)
    for t in range(pid, num_tiles, nprog):
        idx = t * B + ar
        m = idx < N
        off = _offset(idx, SHAPE, STRIDES)
        x = tl.load(X + off, m, other=0).to(tl.float32)
        if IS_FP32:
            v = tl.div_rn(x, s)
        else:
            v = (x * pre) * inv
        tl.store(Q + idx, tl.clamp(v, -448.0, 448.0), m)


@triton.jit
def _small(
    X,
    Q,
    S,
    N,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.arange(0, B)
    m = idx < N
    off = _offset(idx, SHAPE, STRIDES)
    xb = tl.load(X + off, m, other=0)
    IS_BF16: tl.constexpr = X.dtype.element_ty == tl.bfloat16
    IS_FP32: tl.constexpr = X.dtype.element_ty == tl.float32
    if IS_FP32:
        raw = xb.to(tl.uint32, bitcast=True)
        a = tl.max((raw & 0x7FFFFFFF).to(tl.int32), 0).to(
            tl.float32, bitcast=True
        )
    else:
        raw = xb.to(tl.uint16, bitcast=True)
        m16 = tl.max(raw & 0x7FFF, 0)
        if IS_BF16:
            a = (m16.to(tl.int32) << 16).to(tl.float32, bitcast=True)
        else:
            a = m16.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    s = a / 448.0
    tl.store(S, s)
    pre = tl.where((a > 0.0) & (a < 1e-30), 18446744073709551616.0, 1.0)
    inv = 1.0 / (s * pre)
    x = xb.to(tl.float32)
    if IS_FP32:
        v = tl.div_rn(x, s)
    else:
        v = (x * pre) * inv
    tl.store(Q + idx, v, m)


@triton.jit
def _finish(
    X,
    P,
    Q,
    S,
    N,
    K,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    r = tl.arange(0, R)
    pb = tl.load(P + r, r < K, other=0)
    a = tl.max(pb, 0).to(tl.float32, bitcast=True)
    s = a / 448.0
    if pid == 0:
        tl.store(S, s)
    pre = tl.where((a > 0.0) & (a < 1e-30), 18446744073709551616.0, 1.0)
    inv = 1.0 / (s * pre)
    IS_FP32: tl.constexpr = X.dtype.element_ty == tl.float32
    ar = tl.arange(0, B)
    num_tiles = tl.cdiv(N, B)
    for t in range(pid, num_tiles, nprog):
        idx = t * B + ar
        m = idx < N
        off = _offset(idx, SHAPE, STRIDES)
        x = tl.load(X + off, m, other=0).to(tl.float32)
        if IS_FP32:
            v = tl.div_rn(x, s)
        else:
            v = (x * pre) * inv
        tl.store(Q + idx, v, m)


_GRID_MAX = 48


def per_tensor_quant_fp8(input, output_q, output_s, is_static):
    n = input.numel()
    q = torch.empty_like(
        output_q,
        dtype=torch.float8_e4m3fn,
        memory_format=torch.contiguous_format,
    )
    if input.is_contiguous():
        shape, strides = ((1,), (1,))
    else:
        shape = tuple(input.shape)
        strides = tuple(input.stride())
    if is_static:
        s = output_s
        if n <= 16384:
            b, nw = max(1024, triton.next_power_of_2(n)), 4
        else:
            b, nw = 32768, 2
        grid = min(_GRID_MAX, triton.cdiv(n, b))
        _quant[grid,](input, q, s, n, shape, strides, b, num_warps=nw)
    else:
        s = torch.empty_like(
            output_s,
            dtype=torch.float32,
            memory_format=torch.contiguous_format,
        )
        if n <= 16384:
            _small[1,](
                input,
                q,
                s,
                n,
                shape,
                strides,
                triton.next_power_of_2(n),
                num_warps=4,
            )
        else:
            if n <= 65536:
                b1, nw1 = 4096, 4
            elif n <= 4194304:
                b1, nw1 = 8192, 4
            else:
                b1, nw1 = 32768, 2
            g1 = min(_GRID_MAX, triton.cdiv(n, b1))
            p = torch.empty((g1,), dtype=torch.int32, device=input.device)
            _partial[g1,](input, p, n, shape, strides, b1, num_warps=nw1)
            if n > 8388608:
                b2, nw2 = 32768, 2
            else:
                b2, nw2 = 16384, 4
            g2 = min(_GRID_MAX, triton.cdiv(n, b2))
            _finish[g2,](
                input,
                p,
                q,
                s,
                n,
                g1,
                shape,
                strides,
                64,
                b2,
                num_warps=nw2,
            )
    return (q, s)


__all__ = ["per_tensor_quant_fp8"]

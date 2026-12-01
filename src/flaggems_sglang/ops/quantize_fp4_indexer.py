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

_GRID_CAP = 65535


@triton.jit
def _maximum_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _e2m1_half_code(v):
    v = v.to(tl.float16)
    q025 = tl.full((), 0.25, tl.float16)
    q075 = tl.full((), 0.75, tl.float16)
    q125 = tl.full((), 1.25, tl.float16)
    q175 = tl.full((), 1.75, tl.float16)
    q250 = tl.full((), 2.5, tl.float16)
    q350 = tl.full((), 3.5, tl.float16)
    q500 = tl.full((), 5.0, tl.float16)
    ax = tl.abs(v)
    bit2 = ax > q175
    bit1 = ax > tl.where(bit2, q350, q075)
    last = tl.where(
        bit2, tl.where(bit1, q500, q250), tl.where(bit1, q125, q025)
    )
    bit0 = ax > last
    idx = bit2.to(tl.int16) << 2 | bit1.to(tl.int16) << 1 | bit0.to(tl.int16)
    sign = (v < -q025).to(tl.int16) << 3
    return idx | sign


@triton.jit
def _e2m1_finite(v, exp):
    raw = v.to(tl.int32, bitcast=True)
    mag = raw & 2147483647
    key = mag - (exp << 23)
    low = 1 + (key > -4194304).to(tl.int32)
    high = (key + 2097151 >> 22) + 2
    idx = tl.where(key < 0, low, high)
    encoded = idx | raw >> 28 & 8
    return tl.where(key > -16777216, encoded, 0)


@triton.jit
def _e2m1_bits(v, exp):
    raw = v.to(tl.int32, bitcast=True)
    mag = raw & 2147483647
    key = mag - (exp << 23)
    low = 1 + (key > -4194304).to(tl.int32)
    high = (key + 2097151 >> 22) + 2
    idx = tl.where(key < 0, low, high)
    idx = tl.where(mag == 2139095040, 7, idx)
    encoded = idx | raw >> 28 & 8
    return tl.where((key > -16777216) & (mag <= 2139095040), encoded, 0)


@triton.jit
def _quantize_packed_scale(X, Y, S, CONFIG: tl.constexpr):
    N: tl.constexpr = CONFIG >> 1
    HIP: tl.constexpr = CONFIG & 1 != 0
    BASE_ROWS: tl.constexpr = (
        1 if N <= 65535 else triton.next_power_of_2(triton.cdiv(N, 65535))
    )
    MIN_ROWS: tl.constexpr = 8 if HIP and N >= 4096 else 4 if N >= 4096 else 1
    ROWS: tl.constexpr = BASE_ROWS if BASE_ROWS > MIN_ROWS else MIN_ROWS
    GPP: tl.constexpr = ROWS * 4
    TAIL: tl.constexpr = N % ROWS != 0
    CG: tl.constexpr = HIP and N >= 4096
    WIDE: tl.constexpr = N > 16777216
    num_groups: tl.constexpr = N * 4
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    groups = pid * GPP + tl.arange(0, GPP)
    lanes = tl.arange(0, 32)
    offsets = groups[:, None] * 32 + lanes[None, :]
    if TAIL:
        x = tl.load(
            X + offsets,
            groups[:, None] < num_groups,
            0,
            cache_modifier=".cg" if CG else "",
        ).to(tl.float32)
    else:
        x = tl.load(X + offsets, cache_modifier=".cg" if CG else "").to(
            tl.float32
        )
    magnitude = x.to(tl.int32, bitcast=True) & 2147483647
    maximum = tl.minimum(tl.max(magnitude, axis=1), 2139095040)
    amax = maximum.to(tl.float32, bitcast=True)
    sf = tl.maximum(tl.div_rn(amax, 6.0), 0.0001)
    bits = sf.to(tl.int32, bitcast=True)
    exp = (bits >> 23 & 255) + (bits & 8388607 != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    if tl.max(maximum, axis=0) < 2139095040:
        code = _e2m1_finite(x, exp[:, None])
    else:
        code = _e2m1_bits(x, exp[:, None])
    even, odd = tl.split(tl.reshape(code, (GPP, 16, 2)))
    packed = even | odd << 4
    shifts = tl.arange(0, 4) * 8
    exp_rows = tl.reshape(exp, (GPP // 4, 4))
    packed_exp = tl.sum(exp_rows << shifts[None, :], axis=1)
    rows = pid * (GPP // 4) + tl.arange(0, GPP // 4)
    target = groups[:, None] * 16 + tl.arange(0, 16)[None, :]
    if TAIL:
        tl.store(Y + target, packed.to(tl.int8), groups[:, None] < num_groups)
        tl.store(S + rows, packed_exp, rows < num_groups // 4)
    else:
        tl.store(Y + target, packed.to(tl.int8))
        tl.store(S + rows, packed_exp)


def _rows_per_program(n):
    if n <= _GRID_CAP:
        return 1
    return 1 << ((n + _GRID_CAP - 1) // _GRID_CAP - 1).bit_length()


def quantize_fp4_indexer(x):
    x = x.contiguous()
    n = x.numel() // 128
    y = x.new_empty((n, 64), dtype=torch.int8)
    sf = x.new_empty((n,), dtype=torch.int32)
    if n == 0:
        return (y, sf)
    hip = bool(torch.version.hip)
    dtype = x.dtype
    rows = 8 if hip and n >= 4096 else 4 if n >= 4096 else 1
    if n > _GRID_CAP:
        rows = max(
            rows, 1 << ((n + _GRID_CAP - 1) // _GRID_CAP - 1).bit_length()
        )
    warps = 4 if rows >= 8 else 2 if dtype == torch.float32 or rows >= 4 else 1
    if dtype == torch.bfloat16 or (dtype == torch.float16 and n >= 4096):
        _quantize_packed_scale.run(
            x,
            y,
            sf,
            n << 1 | hip,
            num_warps=warps,
            num_stages=1,
            grid=((n + rows - 1) // rows,),
            warmup=False,
        )
    else:
        _quantize_packed_scale.run(
            x,
            y,
            sf,
            n * 4,
            GPP=4 * rows,
            TAIL=n % rows != 0,
            num_warps=8,
            num_stages=1,
            grid=((n + rows - 1) // rows,),
            warmup=False,
        )
    return (y, sf)


@triton.jit
def _quantize_cuda_pairs(X, Y, S, CONFIG: tl.constexpr):
    N: tl.constexpr = CONFIG >> 1
    HIP: tl.constexpr = CONFIG & 1 != 0
    BASE_ROWS: tl.constexpr = (
        1 if N <= 65535 else triton.next_power_of_2(triton.cdiv(N, 65535))
    )
    MIN_ROWS: tl.constexpr = 8 if HIP and N >= 4096 else 4 if N >= 4096 else 1
    ROWS: tl.constexpr = BASE_ROWS if BASE_ROWS > MIN_ROWS else MIN_ROWS
    GPP: tl.constexpr = ROWS * 4
    TAIL: tl.constexpr = N % ROWS != 0
    CG: tl.constexpr = HIP and N >= 4096
    WIDE: tl.constexpr = N > 16777216
    num_groups: tl.constexpr = N * 4
    HALF: tl.constexpr = X.dtype.element_ty == tl.float16
    X = X.to(tl.pointer_type(tl.int32))
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    groups = pid * GPP + tl.arange(0, GPP)
    lanes = tl.arange(0, 16)
    offsets = groups[:, None] * 16 + lanes[None, :]
    if TAIL:
        words = tl.load(
            X + offsets,
            groups[:, None] < num_groups,
            0,
            cache_modifier=".cg" if CG else "",
        )
    else:
        words = tl.load(X + offsets, cache_modifier=".cg" if CG else "")
    if HALF:
        even = words.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        odd = (
            (words >> 16)
            .to(tl.uint16)
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
        )
    else:
        even = (words << 16).to(tl.float32, bitcast=True)
        odd = (words & -65536).to(tl.float32, bitcast=True)
    me = even.to(tl.int32, bitcast=True) & 2147483647
    mo = odd.to(tl.int32, bitcast=True) & 2147483647
    maximum = tl.minimum(tl.max(tl.maximum(me, mo), axis=1), 2139095040)
    amax = maximum.to(tl.float32, bitcast=True)
    sf = tl.maximum(tl.div_rn(amax, 6.0), 0.0001)
    bits = sf.to(tl.int32, bitcast=True)
    exp = (bits >> 23 & 255) + (bits & 8388607 != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    if tl.max(maximum, axis=0) < 2139095040:
        if HIP:
            packed = (
                _e2m1_finite(even, exp[:, None])
                | _e2m1_finite(odd, exp[:, None]) << 4
            )
        elif HALF:
            packed = _e2m1_finite_fp16_pairs(words, exp[:, None])
        else:
            packed = _e2m1_finite_bf16_pairs(words, exp[:, None])
    else:
        packed = (
            _e2m1_bits(even, exp[:, None]) | _e2m1_bits(odd, exp[:, None]) << 4
        )
    shifts = tl.arange(0, 4) * 8
    exp_rows = tl.reshape(exp, (GPP // 4, 4))
    packed_exp = tl.sum(exp_rows << shifts[None, :], axis=1)
    rows = pid * (GPP // 4) + tl.arange(0, GPP // 4)
    if TAIL:
        tl.store(Y + offsets, packed.to(tl.int8), groups[:, None] < num_groups)
        tl.store(S + rows, packed_exp, rows < num_groups // 4)
    else:
        tl.store(Y + offsets, packed.to(tl.int8))
        tl.store(S + rows, packed_exp)


@triton.jit
def _e2m1_finite_bf16_pairs(words, exp):
    raw = words.to(tl.uint32)
    base = exp.to(tl.uint32) * 8388736
    biased = (raw | 2147516416) - base
    nonzero = biased + 16711935 >> 15 & 65537
    low2 = biased + 4128831 >> 15 & 65537
    positive = (
        tl.inline_asm_elementwise(
            "prmt.b32 $0, $1, 0, 0xbb99;",
            constraints="=r,r",
            args=[biased],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        & 33489407
    )
    high = biased + 2031647 >> 6 & positive
    code = nonzero + low2 + high
    code = code | raw >> 12 & nonzero << 3
    return (code | code >> 12).to(tl.int32, bitcast=True)


@triton.jit
def _e2m1_finite_fp16_pairs(words, exp):
    raw = words.to(tl.uint32)
    base = (exp.to(tl.uint32) - 112) * 67109888
    biased = (raw | 2147516416) - base
    cutoff = tl.where(exp == 114, 100599295, 134154239)
    nonzero = biased + cutoff >> 15 & 65537
    low2 = biased + 33489407 >> 15 & 65537
    positive = (
        tl.inline_asm_elementwise(
            "prmt.b32 $0, $1, 0, 0xbb99;",
            constraints="=r,r",
            args=[biased],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        & 4128831
    )
    high = biased + 16711935 >> 9 & positive
    code = nonzero + low2 + high
    code = code | raw >> 12 & nonzero << 3
    return (code | code >> 12).to(tl.int32, bitcast=True)


@triton.jit
def _quantize_fp4_indexer_ascend_kernel(
    x_ptr,
    x_fp4_ptr,
    x_sf_ptr,
    num_groups,
    GPP: tl.constexpr,
    TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    groups = pid * GPP + tl.arange(0, GPP)
    lanes = tl.arange(0, 16)
    even_off = groups[:, None] * 32 + lanes[None, :] * 2
    odd_off = even_off + 1
    if TAIL:
        mask = groups < num_groups
        xe = tl.load(x_ptr + even_off, mask=mask[:, None], other=0.0).to(
            tl.float32
        )
        xo = tl.load(x_ptr + odd_off, mask=mask[:, None], other=0.0).to(
            tl.float32
        )
    else:
        xe = tl.load(x_ptr + even_off).to(tl.float32)
        xo = tl.load(x_ptr + odd_off).to(tl.float32)
    ae = tl.abs(xe)
    ao = tl.abs(xo)
    amax = tl.reduce(_maximum_nan(ae, ao), 1, _maximum_nan)
    amax = tl.where(amax == amax, amax, float("inf"))
    bits = amax.to(tl.int32, bitcast=True)
    exp = tl.where(
        bits >= 2139095040, 254, tl.maximum((bits + 4194303 >> 23) - 2, 114)
    )
    scale = (exp << 23).to(tl.float32, bitcast=True)
    if (
        x_ptr.dtype.element_ty == tl.bfloat16
        or x_ptr.dtype.element_ty == tl.float16
    ):
        even_code = _e2m1_half_code(tl.div_rn(xe, scale[:, None]))
        odd_code = _e2m1_half_code(tl.div_rn(xo, scale[:, None]))
    else:
        even_code = _e2m1_code(tl.div_rn(xe, scale[:, None]))
        odd_code = _e2m1_code(tl.div_rn(xo, scale[:, None]))
    packed = even_code & 15 | (odd_code & 15) << 4
    out_off = groups[:, None] * 16 + lanes[None, :]
    if TAIL:
        tl.store(x_fp4_ptr + out_off, packed.to(tl.int8), mask=mask[:, None])
        tl.store(x_sf_ptr + groups, exp.to(tl.int8), mask=mask)
    else:
        tl.store(x_fp4_ptr + out_off, packed.to(tl.int8))
        tl.store(x_sf_ptr + groups, exp.to(tl.int8))


def quantize_fp4_indexer(x):
    x = x.contiguous()
    n = x.numel() // 128
    if n > _GRID_CAP * 32:
        x = x.view(-1, 128)
    x_fp4 = x.new_empty((n, 64), dtype=torch.int8)
    x_sf = x.new_empty((n,), dtype=torch.int32)
    rows = (
        (128 if n >= 65536 and x.dtype != torch.float32 else 64)
        if n >= 8192
        else 32
    )
    gpp = 4 * rows
    for start in range(0, n, _GRID_CAP * 32):
        count = min(n - start, _GRID_CAP * 32)
        if start == 0:
            block_x, block_y, block_sf = (x, x_fp4, x_sf)
        else:
            block_x, block_y, block_sf = (
                x[start:],
                x_fp4[start:],
                x_sf[start:],
            )
        _quantize_fp4_indexer_ascend_kernel.run(
            block_x,
            block_y,
            block_sf.view(torch.int8),
            count * 4,
            GPP=gpp,
            TAIL=count % rows != 0,
            num_warps=8,
            num_stages=1,
            grid=((count + rows - 1) // rows,),
            warmup=False,
        )
    return (x_fp4, x_sf)


__all__ = ["quantize_fp4_indexer"]


__all__ = ["quantize_fp4_indexer"]

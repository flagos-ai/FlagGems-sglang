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

"""mla_kv_pack_quantize_fp8 for RDNA3 (gfx1100).

Same encoding as the generic op, bit for bit. From 256 tokens, when the
nope, rope and value widths are powers of two of at least four, the fp8 codes
are packed four per 32-bit word before they are stored, and the heads of a
token share one program up to 8192 lanes.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _encode(
    value,
    E4: tl.constexpr,
    original,
    SIGN: tl.constexpr,
    CANON_NAN: tl.constexpr = False,
):
    M: tl.constexpr = 3 if E4 else 2
    BIAS: tl.constexpr = 7 if E4 else 15
    MAX: tl.constexpr = 448.0 if E4 else 57344.0
    raw = value.to(tl.uint32, bitcast=True)
    sign = (
        original.to(tl.uint16, bitcast=True).to(tl.uint32) >> 8 ^ SIGN
    ) & 128
    mag = tl.minimum(
        raw & 2147483647,
        tl.full((), MAX, tl.float32).to(tl.uint32, bitcast=True),
    )
    exponent = tl.maximum(mag & 2139095040, 128 - BIAS << 23)
    magic = (exponent + (23 - M << 23)).to(tl.float32, bitcast=True)
    rounded = (mag.to(tl.float32, bitcast=True) + magic).to(
        tl.uint32, bitcast=True
    )
    code = rounded + (exponent >> 23 - M) - (128 - BIAS << M)
    if CANON_NAN:
        return tl.where(
            value != value, tl.full((), 127, tl.uint32), code | sign
        ).to(tl.uint8)
    else:
        if SIGN == 128:
            sign = tl.where(original != original, sign ^ 128, sign)
        code = tl.where(value != value, 127, code)
        return (code | sign).to(tl.uint8)


@triton.jit
def _encode_unit_pair(original, E4: tl.constexpr, SIGN: tl.constexpr):
    M: tl.constexpr = 3 if E4 else 2
    SHIFT: tl.constexpr = 7 - M
    MAX_BITS: tl.constexpr = 17376 if E4 else 18272
    MIN_BITS: tl.constexpr = 15488 if E4 else 14464
    MAGIC_BITS: tl.constexpr = 16000 if E4 else 15104
    ROUND: tl.constexpr = (1 << SHIFT - 1) - 1 + (64 << SHIFT)
    return tl.inline_asm_elementwise(
        (
            f"{{\n"
            f"        .reg .b32 maximum, magic, one;\n"
            f"        mov.b32 maximum, {MAX_BITS * 65537};\n"
            f"        mov.b32 magic, {MAGIC_BITS * 65537};\n"
            f"        mov.b32 one, 0x3f803f80;\n"
            f"        .reg .b32 rawmag, mag, parity, rounded, normal, sub, selector, code, nan, sign;\n"
            f"        and.b32 rawmag, $1, 0x7fff7fff;\n"
            f"        min.bf16x2 mag, rawmag, maximum;\n"
            f"        shr.u32 parity, mag, {SHIFT};\n"
            f"        and.b32 parity, parity, 0x00010001;\n"
            f"        add.u32 rounded, mag, {ROUND * 65537};\n"
            f"        add.u32 rounded, rounded, parity;\n"
            f"        shr.u32 normal, rounded, {SHIFT};\n"
            f"        fma.rn.bf16x2 sub, mag, one, magic;\n"
            f"        add.u32 selector, mag, {(32768 - MIN_BITS) * 65537};\n"
            f"        prmt.b32 selector, selector, selector, 0xbb99;\n"
            f"        xor.b32 code, normal, sub;\n"
            f"        and.b32 code, code, selector;\n"
            f"        xor.b32 code, code, sub;\n"
            f"        and.b32 code, code, 0x007f007f;\n"
            f"        add.u32 nan, rawmag, 0x007f007f;\n"
            f"        prmt.b32 nan, nan, nan, 0xbb99;\n"
            f"        shr.u32 sign, $1, 8;\n"
            f"        xor.b32 sign, sign, {SIGN * 65537};\n"
            f"        lop3.b32 sign, sign, nan, 0x00800080, 0x20;\n"
            f"        and.b32 nan, nan, 0x007f007f;\n"
            f"        or.b32 code, code, nan;\n"
            f"        or.b32 code, code, sign;\n"
            f"        mov.b32 $0, code;\n"
            f"        }}"
        ),
        constraints="=r,r",
        args=[original.to(tl.uint16, bitcast=True)],
        dtype=tl.uint16,
        is_pure=True,
        pack=2,
    ).to(tl.uint8)


@triton.jit
def _encode_select(
    original,
    SCALE: tl.constexpr,
    E4: tl.constexpr,
    SIGN: tl.constexpr,
    STREAM: tl.constexpr,
):
    if (
        not STREAM
        and original.dtype == tl.bfloat16
        and (SCALE == 1.0 or SCALE == -1.0)
        and (original.type.numel >= 2)
    ):
        return _encode_unit_pair(original, E4, SIGN)
    if STREAM and SCALE != SCALE:
        return tl.full(original.shape, 127 | SIGN, tl.uint8)
    if STREAM and SCALE >= -(2.0 ** (-150)) and (SCALE <= 2.0 ** (-150)):
        encoded = _encode(
            original.to(tl.float32) * SCALE, E4, original, SIGN, False
        )
        return tl.where(
            tl.abs(original.to(tl.float32)) == float("inf"),
            tl.full((), 255, tl.uint8),
            encoded,
        )
    if STREAM and (
        SCALE >= 2.0**128 - 2.0**103 or SCALE <= -(2.0**128 - 2.0**103)
    ):
        encoded = _encode(
            original.to(tl.float32) * SCALE, E4, original, SIGN, False
        )
        return tl.where(original == 0, tl.full((), 255, tl.uint8), encoded)
    return _encode(
        original.to(tl.float32) * SCALE, E4, original, SIGN, not STREAM
    )


@triton.jit
def _pack4(code):
    # [..., W] uint8 -> [..., W // 4] uint32, byte j of each word from
    # element 4 * i + j
    shape: tl.constexpr = code.shape
    if len(shape) == 1:
        words = tl.reshape(code.to(tl.uint32), (shape[0] // 4, 2, 2))
    else:
        words = tl.reshape(code.to(tl.uint32), (shape[0], shape[1] // 4, 2, 2))
    even, odd = tl.split(words)
    b0, b2 = tl.split(even)
    b1, b3 = tl.split(odd)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@triton.jit
def _shared_tile(K, P, V, K_OUT, W, META: tl.constexpr, token, head_group):
    STREAM: tl.constexpr = META[16]
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    N: tl.constexpr = META[2]
    PE: tl.constexpr = META[3]
    D: tl.constexpr = META[4]
    KS: tl.constexpr = META[5]
    KH: tl.constexpr = META[6]
    PS: tl.constexpr = META[7]
    VS: tl.constexpr = META[8]
    VH: tl.constexpr = META[9]
    K_SCALE: tl.constexpr = META[10]
    V_SCALE: tl.constexpr = META[11]
    E4: tl.constexpr = META[12]
    BR: tl.constexpr = META[13]
    K_SIGN: tl.constexpr = META[14]
    V_SIGN: tl.constexpr = META[15]
    WIDE: tl.constexpr = (
        (R // H - 1) * KS + (H - 1) * KH + N - 1 > 2147483647
        or (R // H - 1) * PS + PE - 1 > 2147483647
        or (R // H - 1) * VS + (H - 1) * VH + D - 1 > 2147483647
        or (R * (N + PE) - 1 > 2147483647)
        or (R * D - 1 > 2147483647)
        or (KS > 2147483647)
        or (KH > 2147483647)
        or (PS > 2147483647)
        or (VS > 2147483647)
        or (VH > 2147483647)
        or (H > 2147483647)
        or (N + PE > 2147483647)
        or (D > 2147483647)
    )
    if WIDE:
        token = token.to(tl.int64)
        head_group = head_group.to(tl.int64)
    head = head_group * BR + tl.arange(0, BR)
    rows = token * H + head
    n = tl.arange(
        0, (1 << (N - 1).bit_length() if N > 0 else 0) if N > 0 else 1
    )
    pe = tl.arange(
        0, (1 << (PE - 1).bit_length() if PE > 0 else 0) if PE > 0 else 1
    )
    d = tl.arange(
        0, (1 << (D - 1).bit_length() if D > 0 else 0) if D > 0 else 1
    )
    kval = tl.load(
        K + token * KS + head[:, None] * KH + n[None, :],
        (head[:, None] < H) & (n[None, :] < N),
        other=0,
        cache_modifier=".cg" if STREAM else "",
    )
    pval = tl.load(
        P + token * PS + pe,
        pe < PE,
        other=0,
        cache_modifier=".cg" if STREAM else "",
    )
    vval = tl.load(
        V + token * VS + head[:, None] * VH + d[None, :],
        (head[:, None] < H) & (d[None, :] < D),
        other=0,
        cache_modifier=".cg" if STREAM else "",
    )
    PACK: tl.constexpr = (
        STREAM == 2
        and N >= 4
        and PE >= 4
        and D >= 4
        and N == (1 << (N - 1).bit_length() if N > 0 else 0)
        and PE == (1 << (PE - 1).bit_length() if PE > 0 else 0)
        and D == (1 << (D - 1).bit_length() if D > 0 else 0)
    )
    if PACK:
        kout32 = K_OUT.to(tl.pointer_type(tl.uint32))
        vout32 = W.to(tl.pointer_type(tl.uint32))
        row_ok = (head < H)[:, None]
        ROW_K: tl.constexpr = (N + PE) // 4
        n4 = tl.arange(0, N // 4)
        pe4 = tl.arange(0, PE // 4)
        d4 = tl.arange(0, D // 4)
        tl.store(
            kout32 + rows[:, None] * ROW_K + n4[None, :],
            _pack4(_encode_select(kval, K_SCALE, E4, K_SIGN, STREAM)),
            row_ok,
            cache_modifier=".cs" if STREAM else "",
        )
        pcode = _pack4(_encode_select(pval, K_SCALE, E4, K_SIGN, STREAM))
        tl.store(
            kout32 + rows[:, None] * ROW_K + N // 4 + pe4[None, :],
            tl.broadcast_to(pcode[None, :], (BR, PE // 4)),
            row_ok,
            cache_modifier=".cs" if STREAM else "",
        )
        tl.store(
            vout32 + rows[:, None] * (D // 4) + d4[None, :],
            _pack4(_encode_select(vval, V_SCALE, E4, V_SIGN, STREAM)),
            row_ok,
            cache_modifier=".cs" if STREAM else "",
        )
    else:
        kout = K_OUT.to(tl.pointer_type(tl.uint8))
        vout = W.to(tl.pointer_type(tl.uint8))
        tl.store(
            kout + rows[:, None] * (N + PE) + n[None, :],
            _encode_select(kval, K_SCALE, E4, K_SIGN, STREAM),
            (head[:, None] < H) & (n[None, :] < N),
            cache_modifier=".cs" if STREAM else "",
        )
        tl.store(
            kout + rows[:, None] * (N + PE) + N + pe[None, :],
            _encode_select(pval, K_SCALE, E4, K_SIGN, STREAM)[None, :],
            (head[:, None] < H) & (pe[None, :] < PE),
            cache_modifier=".cs" if STREAM else "",
        )
        tl.store(
            vout + rows[:, None] * D + d[None, :],
            _encode_select(vval, V_SCALE, E4, V_SIGN, STREAM),
            (head[:, None] < H) & (d[None, :] < D),
            cache_modifier=".cs" if STREAM else "",
        )


@triton.jit
def _shared(K, P, V, K_OUT, W, META: tl.constexpr):
    _shared_tile(K, P, V, K_OUT, W, META, tl.program_id(0), tl.program_id(1))


@triton.jit
def _shared_bounded(K, P, V, K_OUT, W, META: tl.constexpr):
    GROUPS: tl.constexpr = triton.cdiv(META[1], META[13])
    TOTAL: tl.constexpr = META[0] // META[1] * GROUPS
    start = tl.program_id(0).to(tl.int64)
    stop = tl.full((), TOTAL, tl.int64)
    for work in range(start, stop, tl.num_programs(0)):
        _shared_tile(K, P, V, K_OUT, W, META, work // GROUPS, work % GROUPS)


@triton.jit(do_not_specialize=["O_ADDR", "W_ADDR"])
def _address_shared(K, P, V, O_ADDR, W_ADDR, META: tl.constexpr):
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    N: tl.constexpr = META[2]
    PE: tl.constexpr = META[3]
    D: tl.constexpr = META[4]
    LAYOUT: tl.constexpr = META[5]
    if LAYOUT is None:
        STRIDES: tl.constexpr = (H * N, N, PE, H * D, D)
    else:
        STRIDES: tl.constexpr = LAYOUT
    FULL_META: tl.constexpr = (
        R,
        H,
        N,
        PE,
        D,
        STRIDES[0],
        STRIDES[1],
        STRIDES[2],
        STRIDES[3],
        STRIDES[4],
        META[6],
        META[7],
        META[8],
        META[9],
        META[10],
        META[11],
        META[12],
    )
    output = tl.multiple_of(
        O_ADDR.to(tl.uint64).to(tl.pointer_type(tl.uint8)), 16
    )
    values = tl.multiple_of(
        W_ADDR.to(tl.uint64).to(tl.pointer_type(tl.uint8)), 16
    )
    _shared(K, P, V, output, values, FULL_META)


@triton.jit(do_not_specialize=["O_ADDR", "W_ADDR"])
def _address_shared_bounded(K, P, V, O_ADDR, W_ADDR, META: tl.constexpr):
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    N: tl.constexpr = META[2]
    PE: tl.constexpr = META[3]
    D: tl.constexpr = META[4]
    LAYOUT: tl.constexpr = META[5]
    if LAYOUT is None:
        STRIDES: tl.constexpr = (H * N, N, PE, H * D, D)
    else:
        STRIDES: tl.constexpr = LAYOUT
    FULL_META: tl.constexpr = (
        R,
        H,
        N,
        PE,
        D,
        STRIDES[0],
        STRIDES[1],
        STRIDES[2],
        STRIDES[3],
        STRIDES[4],
        META[6],
        META[7],
        META[8],
        META[9],
        META[10],
        META[11],
        META[12],
    )
    output = tl.multiple_of(
        O_ADDR.to(tl.uint64).to(tl.pointer_type(tl.uint8)), 16
    )
    values = tl.multiple_of(
        W_ADDR.to(tl.uint64).to(tl.pointer_type(tl.uint8)), 16
    )
    _shared_bounded(K, P, V, output, values, FULL_META)


def mla_kv_pack_quantize_fp8(
    k_nope, k_pe, v, k_scale_inv, v_scale_inv, fp8_dtype
):
    s, heads, nope = k_nope.shape
    rope = k_pe.shape[-1]
    width = v.shape[-1]
    k_out = torch.empty(
        (s, heads, nope + rope), device=k_nope.device, dtype=fp8_dtype
    )
    v_out = torch.empty((s, heads, width), device=v.device, dtype=fp8_dtype)
    rows = s * heads
    if rows == 0 or (nope + rope == 0 and width == 0):
        return (k_out, v_out)
    lane_width = (
        1 << (max(nope, rope, width) - 1).bit_length()
        if max(nope, rope, width)
        else 0
    )
    # Fewer than 256 tokens are launch bound and keep the generic config.
    lanes = 8192 if s >= 256 else 4096
    block_rows = min(
        32,
        1 << (heads - 1).bit_length() if heads else 0,
        max(1, lanes // lane_width),
    )
    num_warps = 16 if block_rows * lane_width >= 8192 else 4
    if k_nope.is_contiguous() and k_pe.is_contiguous() and v.is_contiguous():
        layout = None
    else:
        k_strides = k_nope.stride()
        v_strides = v.stride()
        layout = (
            k_strides[0],
            k_strides[1],
            k_pe.stride(0),
            v_strides[0],
            v_strides[1],
        )
    meta = (
        rows,
        heads,
        nope,
        rope,
        width,
        layout,
        k_scale_inv,
        v_scale_inv,
        fp8_dtype == torch.float8_e4m3fn,
        block_rows,
        128 if math.copysign(1.0, k_scale_inv) < 0 else 0,
        128 if math.copysign(1.0, v_scale_inv) < 0 else 0,
        # streaming loads and stores; 2 also packs the stores
        2 if s >= 256 else 1,
    )
    if rows:
        k_address = k_out.data_ptr()
        v_address = v_out.data_ptr()
        assert k_address % 16 == 0 and v_address % 16 == 0
        head_groups = (heads + block_rows - 1) // block_rows
        if s <= 2147483647 and head_groups <= 65535:
            _address_shared[s, head_groups](
                k_nope,
                k_pe,
                v,
                k_address,
                v_address,
                meta,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
        else:
            _address_shared_bounded[min(s * head_groups, 65535),](
                k_nope,
                k_pe,
                v,
                k_address,
                v_address,
                meta,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
    return (k_out, v_out)


__all__ = ["mla_kv_pack_quantize_fp8"]

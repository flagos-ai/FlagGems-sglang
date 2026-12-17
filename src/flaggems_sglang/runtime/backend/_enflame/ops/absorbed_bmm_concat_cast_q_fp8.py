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


# GCU lacks a usable fp8 cast intrinsic and PTX inline asm, so build the
# float8_e4m3fn code from the fp32 bit pattern.
@triton.jit
def _encode_fp8(bf):
    raw16 = bf.to(tl.uint16, bitcast=True)
    mag = raw16 & 32767
    magc = tl.minimum(mag, 17376)
    exponent = tl.maximum(magc >> 7, 121)
    magic_bits = exponent.to(tl.uint32) * 8388616 + 167771192
    absolute = (magc.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    rounded = (absolute + magic_bits.to(tl.float32, bitcast=True)).to(
        tl.uint32, bitcast=True
    )
    code = tl.where(bf != bf, 127, rounded)
    sign = (raw16 & 32768).to(tl.uint32) >> 8
    return (code | sign).to(tl.uint8)


@triton.jit
def _absorbed_kernel(
    X,
    W,
    R,
    OUT,
    T,
    TM,
    TN,
    NCHUNK,
    NRCHUNK,
    G_UNITS,
    R_UNITS,
    X0,
    X1,
    X2,
    W0,
    W1,
    W2,
    R0,
    R1,
    R2,
    O0,
    O1,
    O2,
    H,
    K,
    N,
    D,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    CHUNK: tl.constexpr,
    RCH: tl.constexpr,
    SINGLE_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_D: tl.constexpr,
    FULL_W: tl.constexpr,
    FULL_X: tl.constexpr,
    FULL_OUT: tl.constexpr,
    FULL_ROPE: tl.constexpr,
    FUSE_ROPE: tl.constexpr,
    SINGLE_D: tl.constexpr,
):
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    n = tl.arange(0, BN)
    kk = tl.arange(0, BK)
    mo = tl.arange(0, BM)
    r = tl.arange(0, BD)
    if FUSE_ROPE:
        total_tasks = G_UNITS + R_UNITS
    else:
        total_tasks = G_UNITS
    for task in range(pid, total_tasks, P):
        if task < G_UNITS:
            unit = task // NCHUNK
            ck = task - unit * NCHUNK
            h = unit // TN
            ni = unit - h * TN
            nb = ni * BN
            mi_start = ck * CHUNK
            mi_end = mi_start + CHUNK
            if mi_end > TM:
                mi_end = TM
            if SINGLE_K:
                if FULL_W:
                    w = tl.load(
                        W + h * W0 + kk[:, None] * W1 + (nb + n)[None, :] * W2
                    )
                elif EVEN_K:
                    w = tl.load(
                        W + h * W0 + kk[:, None] * W1 + (nb + n)[None, :] * W2,
                        mask=(nb + n)[None, :] < N,
                        other=0,
                    )
                else:
                    w = tl.load(
                        W + h * W0 + kk[:, None] * W1 + (nb + n)[None, :] * W2,
                        mask=(kk[:, None] < K) & ((nb + n)[None, :] < N),
                        other=0,
                    )
                for mi in range(mi_start, mi_end):
                    mb = mi * BM
                    if FULL_X:
                        x = tl.load(
                            X
                            + (mb + mo)[:, None] * X0
                            + h * X1
                            + kk[None, :] * X2
                        )
                    elif EVEN_K:
                        x = tl.load(
                            X
                            + (mb + mo)[:, None] * X0
                            + h * X1
                            + kk[None, :] * X2,
                            mask=(mb + mo)[:, None] < T,
                            other=0,
                        )
                    elif EVEN_M:
                        x = tl.load(
                            X
                            + (mb + mo)[:, None] * X0
                            + h * X1
                            + kk[None, :] * X2,
                            mask=kk[None, :] < K,
                            other=0,
                        )
                    else:
                        x = tl.load(
                            X
                            + (mb + mo)[:, None] * X0
                            + h * X1
                            + kk[None, :] * X2,
                            mask=((mb + mo)[:, None] < T) & (kk[None, :] < K),
                            other=0,
                        )
                    acc = tl.dot(x, w)
                    code = _encode_fp8(acc.to(tl.bfloat16))
                    if FULL_OUT:
                        tl.store(
                            OUT
                            + (mb + mo)[:, None] * O0
                            + h * O1
                            + (nb + n)[None, :] * O2,
                            code,
                        )
                    else:
                        om = ((mb + mo)[:, None] < T) & ((nb + n)[None, :] < N)
                        tl.store(
                            OUT
                            + (mb + mo)[:, None] * O0
                            + h * O1
                            + (nb + n)[None, :] * O2,
                            code,
                            mask=om,
                        )
            else:
                for mi in range(mi_start, mi_end):
                    mb = mi * BM
                    acc = tl.zeros((BM, BN), tl.float32)
                    for ki in range(0, tl.cdiv(K, BK)):
                        kk_i = ki * BK + kk
                        if EVEN_M:
                            x = tl.load(
                                X
                                + (mb + mo)[:, None] * X0
                                + h * X1
                                + kk_i[None, :] * X2,
                                mask=kk_i[None, :] < K,
                                other=0,
                            )
                        else:
                            x = tl.load(
                                X
                                + (mb + mo)[:, None] * X0
                                + h * X1
                                + kk_i[None, :] * X2,
                                mask=((mb + mo)[:, None] < T)
                                & (kk_i[None, :] < K),
                                other=0,
                            )
                        if EVEN_N:
                            w = tl.load(
                                W
                                + h * W0
                                + kk_i[:, None] * W1
                                + (nb + n)[None, :] * W2,
                                mask=kk_i[:, None] < K,
                                other=0,
                            )
                        else:
                            w = tl.load(
                                W
                                + h * W0
                                + kk_i[:, None] * W1
                                + (nb + n)[None, :] * W2,
                                mask=(kk_i[:, None] < K)
                                & ((nb + n)[None, :] < N),
                                other=0,
                            )
                        acc = tl.dot(x, w, acc)
                    code = _encode_fp8(acc.to(tl.bfloat16))
                    if FULL_OUT:
                        tl.store(
                            OUT
                            + (mb + mo)[:, None] * O0
                            + h * O1
                            + (nb + n)[None, :] * O2,
                            code,
                        )
                    else:
                        om = ((mb + mo)[:, None] < T) & ((nb + n)[None, :] < N)
                        tl.store(
                            OUT
                            + (mb + mo)[:, None] * O0
                            + h * O1
                            + (nb + n)[None, :] * O2,
                            code,
                            mask=om,
                        )
        else:
            if FUSE_ROPE:
                rt = task - G_UNITS
                rh = rt // NRCHUNK
                rck = rt - rh * NRCHUNK
                rs_start = rck * RCH
                rs_end = rs_start + RCH
                if rs_end > TM:
                    rs_end = TM
                for rmi in range(rs_start, rs_end):
                    rmb = rmi * BM
                    if SINGLE_D:
                        if FULL_ROPE:
                            rv = tl.load(
                                R
                                + (rmb + mo)[:, None] * R0
                                + rh * R1
                                + r[None, :] * R2
                            )
                        elif EVEN_D:
                            rv = tl.load(
                                R
                                + (rmb + mo)[:, None] * R0
                                + rh * R1
                                + r[None, :] * R2,
                                mask=(rmb + mo)[:, None] < T,
                                other=0,
                            )
                        elif EVEN_M:
                            rv = tl.load(
                                R
                                + (rmb + mo)[:, None] * R0
                                + rh * R1
                                + r[None, :] * R2,
                                mask=r[None, :] < D,
                                other=0,
                            )
                        else:
                            rv = tl.load(
                                R
                                + (rmb + mo)[:, None] * R0
                                + rh * R1
                                + r[None, :] * R2,
                                mask=((rmb + mo)[:, None] < T)
                                & (r[None, :] < D),
                                other=0,
                            )
                        rc = _encode_fp8(rv)
                        if FULL_ROPE:
                            tl.store(
                                OUT
                                + (rmb + mo)[:, None] * O0
                                + rh * O1
                                + (N + r)[None, :] * O2,
                                rc,
                            )
                        else:
                            rm = ((rmb + mo)[:, None] < T) & (r[None, :] < D)
                            tl.store(
                                OUT
                                + (rmb + mo)[:, None] * O0
                                + rh * O1
                                + (N + r)[None, :] * O2,
                                rc,
                                mask=rm,
                            )
                    else:
                        for di in range(0, tl.cdiv(D, BD)):
                            rr = di * BD + r
                            rm = ((rmb + mo)[:, None] < T) & (rr[None, :] < D)
                            rv = tl.load(
                                R
                                + (rmb + mo)[:, None] * R0
                                + rh * R1
                                + rr[None, :] * R2,
                                mask=rm,
                                other=0,
                            )
                            rc = _encode_fp8(rv)
                            tl.store(
                                OUT
                                + (rmb + mo)[:, None] * O0
                                + rh * O1
                                + (N + rr)[None, :] * O2,
                                rc,
                                mask=rm,
                            )


@triton.jit
def _rope_kernel(
    R,
    OUT_ADDR,
    TOTAL,
    H,
    D,
    R0,
    R1,
    R2,
    O0,
    O1,
    O2,
    N,
    B: tl.constexpr,
):
    out_u8 = OUT_ADDR.to(tl.uint64).to(tl.pointer_type(tl.uint8))
    for block in range(
        tl.program_id(0), (TOTAL + B - 1) // B, tl.num_programs(0)
    ):
        idx = block * B + tl.arange(0, B)
        r = idx % D
        h = idx // D % H
        t = idx // (H * D)
        val = tl.load(R + t * R0 + h * R1 + r * R2, mask=idx < TOTAL, other=0)
        code = _encode_fp8(val)
        tl.store(
            out_u8 + t * O0 + h * O1 + (N + r) * O2,
            code,
            mask=idx < TOTAL,
        )


@triton.jit
def _copy_active_output(
    SOURCE, OUT_ADDR, T, H, C, O0, O1, O2, B: tl.constexpr
):
    total = T * H * C
    out_u8 = OUT_ADDR.to(tl.uint64).to(tl.pointer_type(tl.uint8))
    for block in range(
        tl.program_id(0), (total + B - 1) // B, tl.num_programs(0)
    ):
        idx = block * B + tl.arange(0, B)
        c = idx % C
        h = idx // C % H
        t = idx // (H * C)
        val = tl.load(SOURCE + idx, mask=idx < total, other=0)
        tl.store(out_u8 + t * O0 + h * O1 + c * O2, val, mask=idx < total)


def _active_inputs_overlap(
    t,
    h,
    k,
    n,
    d,
    output_address,
    os,
    q_address,
    xs,
    w_address,
    ws,
    r_address,
    rs,
):
    if t == 0 or h == 0 or n + d == 0:
        return False
    output_end = (
        output_address
        + 1
        + (t - 1) * os[0]
        + (h - 1) * os[1]
        + (n + d - 1) * os[2]
    )
    if n > 0 and k > 0:
        if q_address < output_end and output_address < q_address + 2 * (
            1 + (t - 1) * xs[0] + (h - 1) * xs[1] + (k - 1) * xs[2]
        ):
            return True
        if w_address < output_end and output_address < w_address + 2 * (
            1 + (h - 1) * ws[0] + (k - 1) * ws[1] + (n - 1) * ws[2]
        ):
            return True
    if (
        d > 0
        and r_address < output_end
        and (
            output_address
            < r_address
            + 2 * (1 + (t - 1) * rs[0] + (h - 1) * rs[1] + (d - 1) * rs[2])
        )
    ):
        return True
    return False


def _select_tile(dim, tiers):
    for limit, size in tiers:
        if dim >= limit:
            return size
    return tiers[-1][1]


def absorbed_bmm_concat_cast_q_fp8(q_fp8_pad, q_nope, w_kc, q_rope, num_heads):
    n = w_kc.shape[-1]
    if n != 0:
        out = q_fp8_pad
        t, _, k = q_nope.shape
        h = num_heads
        d = q_rope.shape[-1]
        if t == 0 or h == 0:
            return out
        output_address = out.data_ptr()
        os = out.stride()
        xs = q_nope.stride()
        ws = w_kc.stride()
        rs = q_rope.stride()
        needs_temporary = _active_inputs_overlap(
            t,
            h,
            k,
            n,
            d,
            output_address,
            os,
            q_nope.data_ptr(),
            xs,
            w_kc.data_ptr(),
            ws,
            q_rope.data_ptr(),
            rs,
        )
        if needs_temporary:
            original_address, original_strides = output_address, os
            raw = torch.empty(
                (t, h, n + d), dtype=q_fp8_pad.dtype, device=q_fp8_pad.device
            )
            output_address, os = raw.data_ptr(), raw.stride()
        else:
            raw = out
        if t >= 256:
            bm, bn = 256, 128
        else:
            bm = _select_tile(t, ((128, 128), (64, 64), (32, 32), (1, 16)))
            bn = _select_tile(
                n,
                ((256, 256), (128, 128), (64, 64), (32, 32), (1, 16)),
            )
        bk, bd = 128, 64
        tm = (t + bm - 1) // bm
        tn = (n + bn - 1) // bn
        chunk = 2 if tm >= 2 else 1
        nchunk = (tm + chunk - 1) // chunk
        rch = 4 if tm >= 4 else 1
        nrchunk = (tm + rch - 1) // rch
        fuse_rope = d > 0
        g_units = h * tn * nchunk
        r_units = h * nrchunk if fuse_rope else 0
        grid = (min(max(g_units + r_units, 1), 48),)
        even_m = t % bm == 0
        even_n = n % bn == 0
        even_k = k == bk
        even_d = d == bd
        _absorbed_kernel[grid](
            q_nope,
            w_kc,
            q_rope,
            raw.view(torch.uint8),
            t,
            tm,
            tn,
            nchunk,
            nrchunk,
            g_units,
            r_units,
            *xs,
            *ws,
            *rs,
            *os,
            h,
            k,
            n,
            d,
            BM=bm,
            BN=bn,
            BK=bk,
            BD=bd,
            CHUNK=chunk,
            RCH=rch,
            SINGLE_K=(k <= bk),
            EVEN_K=even_k,
            EVEN_M=even_m,
            EVEN_N=even_n,
            EVEN_D=even_d,
            FULL_W=(even_n and even_k),
            FULL_X=(even_m and even_k),
            FULL_OUT=(even_m and even_n),
            FULL_ROPE=(even_m and even_d),
            FUSE_ROPE=fuse_rope,
            SINGLE_D=(d <= bd),
            num_warps=1 if t <= 16 else 2,
        )
        if needs_temporary:
            total = t * h * (n + d)
            _copy_active_output[(min(max((total + 511) // 512, 1), 65535),)](
                raw.view(torch.uint8),
                original_address,
                t,
                h,
                n + d,
                *original_strides,
                B=512,
                num_warps=4,
            )
        return out
    t, h, d = (q_nope.shape[0], num_heads, q_rope.shape[-1])
    if t > 0 and h > 0 and d > 0:
        out = q_fp8_pad
        output_address = out.data_ptr()
        os = out.stride()
        rs = q_rope.stride()
        needs_temporary = _active_inputs_overlap(
            t,
            h,
            0,
            0,
            d,
            output_address,
            os,
            0,
            (0, 0, 0),
            0,
            (0, 0, 0),
            q_rope.data_ptr(),
            rs,
        )
        if needs_temporary:
            original_address, original_strides = output_address, os
            raw = torch.empty(
                (t, h, d), dtype=q_fp8_pad.dtype, device=q_fp8_pad.device
            )
            output_address, os = raw.data_ptr(), raw.stride()
        total = t * h * d
        _rope_kernel[(min(max((total + 511) // 512, 1), 65535),)](
            q_rope,
            output_address,
            total,
            h,
            d,
            *rs,
            *os,
            0,
            B=512,
            num_warps=4,
        )
        if needs_temporary:
            total = t * h * d
            _copy_active_output[(min(max((total + 511) // 512, 1), 65535),)](
                raw.view(torch.uint8),
                original_address,
                t,
                h,
                d,
                *original_strides,
                B=512,
                num_warps=4,
            )
    return q_fp8_pad


__all__ = ["absorbed_bmm_concat_cast_q_fp8"]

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


@triton.jit
def _decode(q, FNUZ: tl.constexpr):
    q = q.to(tl.uint32)
    a = q & 127
    e = a >> 3
    m = a & 7
    if FNUZ:
        normal = (e + 119 << 23 | m << 20).to(tl.float32, bitcast=True)
        v = tl.where(e == 0, m.to(tl.float32) * 0.0009765625, normal)
    else:
        normal = (e + 120 << 23 | m << 20).to(tl.float32, bitcast=True)
        v = tl.where(e == 0, m.to(tl.float32) * 0.001953125, normal)
    v = (v.to(tl.uint32, bitcast=True) | (q & 128) << 24).to(
        tl.float32, bitcast=True
    )
    if FNUZ:
        return tl.where(q == 128, float("nan"), v)
    else:
        return tl.where(a == 127, float("nan"), v)


@triton.jit
def _packboth(
    Q,
    R,
    K,
    I,
    QP,
    KP,
    S: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    Q2: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    K0: tl.constexpr,
    K2: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    T: tl.constexpr,
    GATHER: tl.constexpr,
    FNUZ: tl.constexpr,
    B: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        BR: tl.constexpr = B // 512
        nq_rows = S * H
        nqb = (nq_rows + BR - 1) // BR
        dw = tl.arange(0, 512)
        if pid < nqb:
            r = pid * BR + tl.arange(0, BR)
            rmask = r < nq_rows
            s = r // H
            h = r % H
            q = tl.load(
                Q + s[:, None] * Q0 + h[:, None] * Q1 + dw[None, :] * Q2,
                rmask[:, None] & (dw[None, :] < V),
                0,
            )
            tl.store(
                QP + r[:, None] * D + dw[None, :],
                _decode(q, FNUZ),
                rmask[:, None] & (dw[None, :] < V),
            )
            dr = tl.arange(0, 64)
            q = tl.load(
                R + s[:, None] * R0 + h[:, None] * R1 + dr[None, :] * R2,
                rmask[:, None] & (dr[None, :] < D - V),
                0,
            )
            tl.store(
                QP + r[:, None] * D + V + dr[None, :],
                _decode(q, FNUZ),
                rmask[:, None] & (dr[None, :] < D - V),
            )
        else:
            rb = (pid - nqb) * BR + tl.arange(0, BR)
            rmask = rb < N
            if GATHER:
                idx = tl.load(I + (rb // T) * I0 + (rb % T) * I2, rmask, -1)
                valid = rmask & (idx >= 0)
                page = tl.maximum(idx, 0)
            else:
                page = rb
                valid = rmask
            k = tl.load(
                K + page[:, None] * K0 + dw[None, :] * K2,
                valid[:, None] & (dw[None, :] < V),
                0,
            )
            tl.store(
                KP + rb[:, None] * D + dw[None, :],
                _decode(k, FNUZ),
                rmask[:, None] & (dw[None, :] < V),
            )
            dr = tl.arange(0, 64)
            k = tl.load(
                K + page[:, None] * K0 + (V + dr[None, :]) * K2,
                valid[:, None] & (dr[None, :] < D - V),
                0,
            )
            tl.store(
                KP + rb[:, None] * D + V + dr[None, :],
                _decode(k, FNUZ),
                rmask[:, None] & (dr[None, :] < D - V),
            )
    else:
        CH: tl.constexpr = 64
        BR: tl.constexpr = B // 64
        nq_rows = S * H
        nqb = (nq_rows + BR - 1) // BR
        d0 = tl.arange(0, CH)
        if pid < nqb:
            r = pid * BR + tl.arange(0, BR)
            rmask = r < nq_rows
            s = r // H
            h = r % H
            for c in range((V + 63) // 64):
                d = c * CH + d0
                q = tl.load(
                    Q + s[:, None] * Q0 + h[:, None] * Q1 + d[None, :] * Q2,
                    rmask[:, None] & (d[None, :] < V),
                    0,
                )
                tl.store(
                    QP + r[:, None] * D + d[None, :],
                    _decode(q, FNUZ),
                    rmask[:, None] & (d[None, :] < V),
                )
            for c in range((D - V + 63) // 64):
                d = V + c * CH + d0
                dr = d - V
                q = tl.load(
                    R + s[:, None] * R0 + h[:, None] * R1 + dr[None, :] * R2,
                    rmask[:, None] & (d[None, :] < D),
                    0,
                )
                tl.store(
                    QP + r[:, None] * D + d[None, :],
                    _decode(q, FNUZ),
                    rmask[:, None] & (d[None, :] < D),
                )
        else:
            rb = (pid - nqb) * BR + tl.arange(0, BR)
            rmask = rb < N
            if GATHER:
                idx = tl.load(I + (rb // T) * I0 + (rb % T) * I2, rmask, -1)
                valid = rmask & (idx >= 0)
                page = tl.maximum(idx, 0)
            else:
                page = rb
                valid = rmask
            for c in range((D + 63) // 64):
                d = c * CH + d0
                k = tl.load(
                    K + page[:, None] * K0 + d[None, :] * K2,
                    valid[:, None] & (d[None, :] < D),
                    0,
                )
                tl.store(
                    KP + rb[:, None] * D + d[None, :],
                    _decode(k, FNUZ),
                    rmask[:, None] & (d[None, :] < D),
                )


@triton.jit
def _softmax(
    A,
    P,
    T: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    NROWS: tl.constexpr,
):
    if R == 1:
        row = tl.program_id(0)
        n = tl.arange(0, B)
        a = tl.load(A + row * T + n, n < T, -float("inf"))
        m = tl.max(a, 0)
        m = tl.where(m == -float("inf"), 0.0, m)
        p = tl.exp(a - m)
        z = tl.sum(p, 0)
        p = p / tl.where(z > 0, z, 1.0)
        tl.store(P + row * T + n, p, n < T)
    else:
        row = tl.program_id(0) * R + tl.arange(0, R)
        n = tl.arange(0, B)
        rmask = row < NROWS
        a = tl.load(
            A + row[:, None] * T + n[None, :],
            rmask[:, None] & (n[None, :] < T),
            -float("inf"),
        )
        m = tl.max(a, 1)
        m = tl.where(m == -float("inf"), 0.0, m)
        p = tl.exp(a - m[:, None])
        z = tl.sum(p, 1)
        p = p / tl.where(z > 0, z, 1.0)[:, None]
        tl.store(
            P + row[:, None] * T + n[None, :],
            p,
            rmask[:, None] & (n[None, :] < T),
        )


@triton.jit
def _scores(
    Q,
    K,
    I,
    A,
    H: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    SCALE: tl.constexpr,
    GATHER: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    s = tl.program_id(0)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    n = tl.program_id(2) * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    idx = tl.load(I + s * I0 + n * I2, n < T, -1)
    valid = (n < T) & (idx >= 0)
    page = tl.maximum(idx, 0)
    if GATHER:
        page = s * T + n
    acc = tl.zeros((16, BN), tl.float32)
    for start in range(triton.cdiv(D, BK)):
        d = start * BK + r
        q = tl.load(
            Q + (s * H + h[:, None]) * D + d[None, :],
            (h[:, None] < H) & (d[None, :] < D),
            0,
        ).to(tl.bfloat16, bitcast=True)
        k = tl.trans(
            tl.load(
                K + page[:, None] * D + d[None, :],
                valid[:, None] & (d[None, :] < D),
                0,
            )
        ).to(tl.bfloat16, bitcast=True)
        acc = tl.dot(q, k, acc)
    tl.store(
        A + (s * H + h[:, None]) * T + n[None, :],
        tl.where(valid[None, :], acc * SCALE, -float("inf")),
        (h[:, None] < H) & (n[None, :] < T),
    )


@triton.jit
def _values(
    P,
    K,
    I,
    O,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    GATHER: tl.constexpr,
    BN: tl.constexpr,
    BV: tl.constexpr,
):
    s = tl.program_id(0)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.program_id(2) * BV + tl.arange(0, BV)
    n = tl.arange(0, BN)
    acc = tl.zeros((16, BV), tl.float32)
    for start in range(triton.cdiv(T, BN)):
        t = start * BN + n
        idx = tl.load(I + s * I0 + t * I2, t < T, -1)
        valid = (t < T) & (idx >= 0)
        page = tl.maximum(idx, 0)
        if GATHER:
            page = s * T + t
        p = tl.load(
            P + (s * H + h[:, None]) * T + t[None, :],
            (h[:, None] < H) & (t[None, :] < T),
            0,
        )
        v = tl.load(
            K + page[:, None] * D + d[None, :],
            valid[:, None] & (d[None, :] < V),
            0,
        ).to(tl.bfloat16, bitcast=True)
        # GCU bf16 dot loop drops the accumulator; fp16 operands are exact for fp8 values.
        acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc)
    tl.store(
        O + (s * H + h[:, None]) * V + d[None, :],
        acc,
        (h[:, None] < H) & (d[None, :] < V),
    )


@triton.jit
def _softmax_values(
    A,
    K,
    I,
    O,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    GATHER: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    s = tl.program_id(0)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.program_id(2) * BV + tl.arange(0, BV)
    t = tl.arange(0, BT)
    a = tl.load(
        A + (s * H + h[:, None]) * T + t[None, :],
        (h[:, None] < H) & (t[None, :] < T),
        -float("inf"),
    )
    m = tl.max(a, 1)
    m = tl.where(m == -float("inf"), 0.0, m)
    p = tl.exp(a - m[:, None])
    z = tl.sum(p, 1)
    p = (p / tl.where(z > 0, z, 1.0)[:, None]).to(tl.bfloat16)
    idx = tl.load(I + s * I0 + t * I2, t < T, -1)
    page = tl.maximum(idx, 0)
    if GATHER:
        page = s * T + t
    v = tl.load(
        K + page[:, None] * D + d[None, :],
        (t[:, None] < T) & (idx[:, None] >= 0) & (d[None, :] < V),
        0,
    ).to(tl.bfloat16, bitcast=True)
    acc = tl.dot(p, v)
    tl.store(
        O + (s * H + h[:, None]) * V + d[None, :],
        acc,
        (h[:, None] < H) & (d[None, :] < V),
    )


@triton.jit
def _scores_split(
    Q,
    K,
    I,
    A,
    H: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    SCALE: tl.constexpr,
    GATHER: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROWS: tl.constexpr,
    PARTS: tl.constexpr,
):
    part = tl.program_id(2) % PARTS
    s = tl.program_id(0)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    n = tl.program_id(2) // PARTS * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    idx = tl.load(I + s * I0 + n * I2, n < T, -1)
    valid = (n < T) & (idx >= 0)
    page = tl.maximum(idx, 0)
    if GATHER:
        page = s * T + n
    acc = tl.zeros((16, BN), tl.float32)
    for start in range(triton.cdiv(D, PARTS * BK)):
        d = (part * triton.cdiv(D, PARTS * BK) + start) * BK + r
        q = tl.load(
            Q + (s * H + h[:, None]) * D + d[None, :],
            (h[:, None] < H) & (d[None, :] < D),
            0,
        ).to(tl.bfloat16, bitcast=True)
        k = tl.trans(
            tl.load(
                K + page[:, None] * D + d[None, :],
                valid[:, None] & (d[None, :] < D),
                0,
            )
        ).to(tl.bfloat16, bitcast=True)
        acc = tl.dot(q, k, acc)
    tl.store(
        A + part * ROWS * T + (s * H + h[:, None]) * T + n[None, :],
        tl.where(valid[None, :], acc * SCALE, -float("inf")),
        (h[:, None] < H) & (n[None, :] < T),
    )


@triton.jit
def _softmax_split(
    A,
    P,
    T: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    ROWS: tl.constexpr,
    PARTS: tl.constexpr,
):
    if R == 1:
        row = tl.program_id(0)
        n = tl.arange(0, B)
        a = tl.zeros((B,), tl.float32)
        for part in range(PARTS):
            a += tl.load(
                A + row * T + n + part * ROWS * T, n < T, -float("inf")
            )
        m = tl.max(a, 0)
        m = tl.where(m == -float("inf"), 0.0, m)
        p = tl.exp(a - m)
        z = tl.sum(p, 0)
        p = p / tl.where(z > 0, z, 1.0)
        tl.store(P + row * T + n, p, n < T)
    else:
        row = tl.program_id(0) * R + tl.arange(0, R)
        n = tl.arange(0, B)
        rmask = row < ROWS
        a = tl.zeros((R, B), tl.float32)
        for part in range(PARTS):
            a += tl.load(
                A + row[:, None] * T + n[None, :] + part * ROWS * T,
                rmask[:, None] & (n[None, :] < T),
                -float("inf"),
            )
        m = tl.max(a, 1)
        m = tl.where(m == -float("inf"), 0.0, m)
        p = tl.exp(a - m[:, None])
        z = tl.sum(p, 1)
        p = p / tl.where(z > 0, z, 1.0)[:, None]
        tl.store(
            P + row[:, None] * T + n[None, :],
            p,
            rmask[:, None] & (n[None, :] < T),
        )


@triton.jit
def _softmax_values_split(
    A,
    K,
    I,
    O,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    GATHER: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    ROWS: tl.constexpr,
    PARTS: tl.constexpr,
):
    s = tl.program_id(0)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.program_id(2) * BV + tl.arange(0, BV)
    t = tl.arange(0, BT)
    a = tl.zeros((16, BT), tl.float32)
    for part in range(PARTS):
        a += tl.load(
            A + (s * H + h[:, None]) * T + t[None, :] + part * ROWS * T,
            (h[:, None] < H) & (t[None, :] < T),
            -float("inf"),
        )
    m = tl.max(a, 1)
    m = tl.where(m == -float("inf"), 0.0, m)
    p = tl.exp(a - m[:, None])
    z = tl.sum(p, 1)
    p = (p / tl.where(z > 0, z, 1.0)[:, None]).to(tl.bfloat16)
    idx = tl.load(I + s * I0 + t * I2, t < T, -1)
    page = tl.maximum(idx, 0)
    if GATHER:
        page = s * T + t
    v = tl.load(
        K + page[:, None] * D + d[None, :],
        (t[:, None] < T) & (idx[:, None] >= 0) & (d[None, :] < V),
        0,
    ).to(tl.bfloat16, bitcast=True)
    acc = tl.dot(p, v)
    tl.store(
        O + (s * H + h[:, None]) * V + d[None, :],
        acc,
        (h[:, None] < H) & (d[None, :] < V),
    )


def triton_sparse_mla_fwd(q_nope, q_rope, kv, indices, sm_scale, d_v):
    s, h, _ = q_nope.shape
    d, t = (kv.shape[-1], indices.shape[-1])
    gather = s * t < kv.shape[0]
    nk = s * t if gather else kv.shape[0]
    parts = (
        3
        if d == 576 and s * triton.cdiv(h, 16) * triton.cdiv(t, 64) < 64
        else 1
    )
    fnuz = q_nope.dtype == torch.float8_e4m3fnuz
    qp = torch.empty((s, h, d), device=q_nope.device, dtype=torch.bfloat16)
    kp = torch.empty((nk, d), device=q_nope.device, dtype=torch.bfloat16)
    a = torch.empty(
        (parts, s, h, t), device=q_nope.device, dtype=torch.float32
    )
    out = torch.empty(
        (1, s, h, d_v), device=q_nope.device, dtype=torch.bfloat16
    )
    if t > 256:
        p = torch.empty((s, h, t), device=q_nope.device, dtype=torch.bfloat16)
    qp_u16 = qp.view(torch.uint16)
    kp_u16 = kp.view(torch.uint16)
    q_u8 = q_nope.view(torch.uint8)
    r_u8 = q_rope.view(torch.uint8)
    kv_u8 = kv.view(torch.uint8)
    pack_wide = d == 576 and d_v == 512
    pack_total_rows = s * h + nk
    pack_br = 2
    while pack_br < 32 and pack_total_rows >= pack_br * 64:
        pack_br *= 2
    pack_b = pack_br * (512 if pack_wide else 64)
    _packboth[triton.cdiv(s * h, pack_br) + triton.cdiv(nk, pack_br),](
        q_u8,
        r_u8,
        kv_u8,
        indices,
        qp,
        kp,
        s,
        h,
        nk,
        d,
        d_v,
        *q_nope.stride(),
        *q_rope.stride(),
        kv.stride(0),
        kv.stride(2),
        indices.stride(0),
        indices.stride(2),
        t,
        gather,
        fnuz,
        pack_b,
        pack_wide,
        num_warps=4 if pack_br <= 8 else 2,
    )
    bn = 128
    bk = 128
    if parts > 1:
        _scores_split[s, triton.cdiv(h, 16), triton.cdiv(t, bn) * parts](
            qp_u16,
            kp_u16,
            indices,
            a,
            h,
            d,
            t,
            indices.stride(0),
            indices.stride(2),
            sm_scale,
            gather,
            bn,
            bk,
            s * h,
            parts,
            num_warps=4,
            num_stages=2,
        )
    else:
        _scores[s, triton.cdiv(h, 16), triton.cdiv(t, bn)](
            qp_u16,
            kp_u16,
            indices,
            a,
            h,
            d,
            t,
            indices.stride(0),
            indices.stride(2),
            sm_scale,
            gather,
            bn,
            bk,
            num_warps=4,
            num_stages=2,
        )
    if t <= 256:
        smv_bv = 64 if s <= 2 else 256
        if parts > 1:
            _softmax_values_split[
                s, triton.cdiv(h, 16), triton.cdiv(d_v, smv_bv)
            ](
                a,
                kp_u16,
                indices,
                out,
                h,
                d,
                d_v,
                t,
                indices.stride(0),
                indices.stride(2),
                gather,
                triton.next_power_of_2(t),
                smv_bv,
                s * h,
                parts,
                num_warps=2,
                num_stages=2,
            )
        else:
            _softmax_values[s, triton.cdiv(h, 16), triton.cdiv(d_v, smv_bv)](
                a,
                kp_u16,
                indices,
                out,
                h,
                d,
                d_v,
                t,
                indices.stride(0),
                indices.stride(2),
                gather,
                triton.next_power_of_2(t),
                smv_bv,
                num_warps=2,
                num_stages=2,
            )
    else:
        soft_b = triton.next_power_of_2(t)
        soft_r = 1
        if s * h >= 1024:
            soft_r = 16 if soft_b <= 512 else 8
        if parts > 1:
            _softmax_split[triton.cdiv(s * h, soft_r),](
                a, p, t, soft_b, soft_r, s * h, parts, num_warps=4
            )
        else:
            _softmax[triton.cdiv(s * h, soft_r),](
                a, p, t, soft_b, soft_r, s * h, num_warps=4
            )
        val_bn = 256 if s * triton.cdiv(d_v, 128) < 128 else 128
        _values[s, triton.cdiv(h, 16), triton.cdiv(d_v, 128)](
            p,
            kp_u16,
            indices,
            out,
            h,
            d,
            d_v,
            t,
            indices.stride(0),
            indices.stride(2),
            gather,
            val_bn,
            128,
            num_warps=4,
            num_stages=3,
        )
    return out


__all__ = ["triton_sparse_mla_fwd"]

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

"""Hygon Wave64 tail-write and INT8 compression (v1 default, v0 general)."""

import os
from collections import namedtuple
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.kpool_write_tail_and_maybe_compress import (
    _log_kpool_wrapper_call,
    _round_to_nearest_int,
)
from flaggems_sglang.ops.kpool_write_tail_and_maybe_compress import (
    kpool_write_tail_and_maybe_compress as _generic,
)

# --- Version and target capability guards ---

_selected_version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _selected_version not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_selected_version!r}"
    )

tle = None
if _selected_version == "v1":
    _TLE_ERR = "v1 requires Triton TLE explicit-layout support; use v0."
    try:
        from triton.experimental.tle import language as tle
    except ImportError as error:
        raise ImportError(_TLE_ERR) from error
    _gpu = getattr(tle, "gpu", None)
    _req_tle = ("set_layout", "BlockEncoding", "SlicedEncoding")
    if not all(hasattr(_gpu, n) for n in _req_tle):
        raise ImportError(_TLE_ERR)


def _supports_device(dev):
    return dev is not None and dev >= 0 and torch.cuda.is_available()


def _supports_tle_device(dev):
    if dev is None or dev < 0 or not triton.__version__.startswith("3.6."):
        return False
    arch = getattr(torch.cuda.get_device_properties(dev), "gcnArchName", "")
    return arch.split(":")[0] == "gfx936"


# --- Metadata tuples, Wave64 ASM constants, and shared helpers ---

_Shape = namedtuple("Shape", "ring pool n limit page rounded gate direct cw")
_Strides = namedtuple(
    "Strides", "buf key key_col score score_col tk_batch tk ts_batch ts ape"
)
_Rows = namedtuple("Rows", "key score tail_k tail_s ape")

_LOG2E = tl.constexpr(1.4426950408889634)
_INV_SQRT_128 = tl.constexpr(0.08838834764831845)
_QMAX, _INV_QMAX = tl.constexpr(127.0), tl.constexpr(1.0 / 127.0)
_BM, _BC = "row_mask:0xf bank_mask:", "bound_ctrl:0"
_PAIR_ASM = tl.constexpr("v_add_f32 $0, $2, $3\nv_sub_f32 $1, $2, $3")
_QUAD0, _QUAD1 = (
    tl.constexpr(
        "v_xor_b32 $0, $2, $4\nv_xor_b32 $1, $3, $5\n"
        f"v_add_f32_dpp $0, $2, $0 {p} {_BM}0xf {_BC}\n"
        f"v_add_f32_dpp $1, $3, $1 {p} {_BM}0xf {_BC}"
    )
    for p in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]")
)
_BANK0, _BANK1 = (
    tl.constexpr(
        f"s_nop 1\nv_add_f32_dpp $0, $2, $2 {a} {_BM}{am} {_BC}\n"
        f"v_add_f32_dpp $1, $3, $3 {a} {_BM}{am} {_BC}\n"
        f"v_sub_f32_dpp $0, $2, $2 {s} {_BM}{sm} {_BC}\n"
        f"v_sub_f32_dpp $1, $3, $3 {s} {_BM}{sm} {_BC}"
    )
    for a, s, am, sm in (
        ("row_shl:4", "row_shr:4", "0x5", "0xa"),
        ("row_ror:8", "row_ror:8", "0x3", "0xc"),
    )
)
_SWIZ5_ASM = tl.constexpr(
    "ds_swizzle_b32 $0, $2 offset:16415\nds_swizzle_b32 $1, $3 offset:16415\n"
    "s_waitcnt lgkmcnt(1)\nv_add_f32 $0, $0, $4\n"
    "s_waitcnt lgkmcnt(0)\nv_add_f32 $1, $1, $5"
)


def _plan_smem(req: bool):
    w = (1,) * (1 + int(req)) + (0, 0, 0, 1)
    n = len(w)
    ops = [
        f"s_load_dword{'x2' if x else ''} ${i}, ${n + i}, 0"
        for i, x in enumerate(w)
    ]
    return "\n".join(ops) + "\ns_waitcnt lgkmcnt(0)", ",".join(
        ["=&s"] * n + ["s"] * n
    )


_PS = (_plan_smem(False), _plan_smem(True))
_PLAN_ASM = tl.constexpr((_PS[0][0], _PS[1][0]))
_PLAN_CONS = tl.constexpr((_PS[0][1], _PS[1][1]))


@triton.jit
def _pos_mod(pos, mod: tl.constexpr):
    rem = pos % mod
    return tl.where(rem < 0, rem + mod, rem)


@triton.jit
def _ring_slot(base, offset, RING: tl.constexpr, SAFE: tl.constexpr):
    w = base + offset
    return tl.where(w >= RING, w - RING, w) if SAFE else w % RING


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], tl.float32, True, 1
    )


@triton.jit
def _div_rcp(num, den):
    inv = _rcp(den)
    est = num * inv
    ref = tl.fma(tl.fma(-den, est, num), inv, est)
    return tl.where(tl.abs(est) < float("inf"), ref, est)


@triton.jit
def _asm_pair(asm: tl.constexpr, cons: tl.constexpr, args, lyt: tl.constexpr):
    v = tl.inline_asm_elementwise(asm, cons, args, tl.float32, True, 2)
    return tle.gpu.set_layout(v, lyt)


@triton.jit
def _load_tle(ptr, lyt: tl.constexpr, mask=None):
    v = tl.load(ptr) if mask is None else tl.load(ptr, mask=mask, other=0)
    return tle.gpu.set_layout(v, lyt)


@triton.jit
def _q_u8(x, inv):
    q = _round_to_nearest_int(tl.clamp(x * inv, -_QMAX, _QMAX)).to(tl.int8)
    return q.to(tl.uint8, bitcast=True)


@triton.jit
def _hadamard128_tle(vals, cols, lyt: tl.constexpr):
    c = cols[None, :].to(tl.uint32)
    v = _asm_pair(_PAIR_ASM, "=&v,=&v,v,v", [vals], lyt)
    v = _asm_pair(_QUAD0, "=&v,=&v,v,v,v,v", [v, (c << 30) & 0x80000000], lyt)
    v = _asm_pair(_QUAD1, "=&v,=&v,v,v,v,v", [v, (c << 29) & 0x80000000], lyt)
    v = _asm_pair(_BANK0, "=&v,=&v,v,v", [v], lyt)
    v = _asm_pair(_BANK1, "=&v,=&v,v,v", [v], lyt)
    neg = (v.to(tl.uint32, bitcast=True) ^ ((c << 26) & 0x80000000)).to(
        tl.float32, bitcast=True
    )
    v = _asm_pair(_SWIZ5_ASM, "=&v,=&v,v,v,v,v", [v, neg], lyt)
    p = tl.gather(v, (cols ^ 64)[None, :], axis=1)
    return tl.where((cols[None, :] & 64) == 0, v + p, p - v) * _INV_SQRT_128


@triton.jit
def _wht_stage(v, G: tl.constexpr, S: tl.constexpr):
    lo, hi = tl.split(tl.permute(tl.reshape(v, (G, 2, S)), (0, 2, 1)))
    return tl.reshape(tl.permute(tl.join(lo + hi, lo - hi), (0, 2, 1)), (128,))


@triton.jit
def _quant_store(pooled, buf, loc, cols, S, C, lyt: tl.constexpr = None):
    """WHT-128, INT8 quantization, and paged-cache store (shared v0 & v1)."""
    if lyt is None:
        v = pooled.to(tl.bfloat16).to(tl.float32)
        lo, hi = tl.split(tl.reshape(v, (64, 2)))
        v = tl.reshape(tl.join(lo + hi, lo - hi), (128,))
        v = _wht_stage(_wht_stage(v, 32, 2), 16, 4)
        v = _wht_stage(_wht_stage(_wht_stage(v, 8, 8), 4, 16), 2, 32)
        lo, hi = tl.split(tl.trans(tl.reshape(v, (2, 64))))
        h_lo = ((lo + hi) * _INV_SQRT_128).to(tl.bfloat16).to(tl.float32)
        h_hi = ((lo - hi) * _INV_SQRT_128).to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.maximum(tl.abs(h_lo), tl.abs(h_hi)), axis=0)
    else:
        row = tle.gpu.set_layout(pooled.to(tl.bfloat16).to(tl.float32), lyt)
        row = _hadamard128_tle(row, cols, lyt).to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(row), axis=1, keep_dims=True)
    scale = tl.maximum(amax, 1e-4) * _INV_QMAX
    if C.rounded:
        b = (scale.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000
        scale = b.to(tl.float32, bitcast=True)
        ib = tl.where(b == 0x7F000000, 0x00400000, 0x7F000000 - b)
        inv = tl.where(b == 0x7F000000, 0.0, ib.to(tl.float32, bitcast=True))
    elif lyt is not None:
        e = _rcp(scale)
        r = tl.fma(tl.fma(-scale, e, 1.0), e, e)
        inv = tl.where(scale == float("inf"), 0.0, r)
    else:
        inv = 1.0 / scale
    page, slot = buf + (loc // C.page) * S.buf, loc % C.page
    s_ptr = (page + C.page * 128 + slot * 4).to(tl.pointer_type(tl.float32))
    if lyt is None:
        offs = tl.arange(0, 64)
        tl.store(page + slot * 128 + offs, _q_u8(h_lo, inv))
        tl.store(page + slot * 128 + 64 + offs, _q_u8(h_hi, inv))
        tl.store(s_ptr, scale)
    else:
        c2d = cols[None, :]
        tl.store(page + slot * 128 + c2d, _q_u8(row, inv))
        sv = tle.gpu.set_layout(tl.broadcast_to(scale, (1, 128)), lyt)
        tl.store(s_ptr + c2d, sv, mask=c2d == 0)


# --- General Wave64 (v0 / fallback) kernel ---


@triton.jit
def _write_drafts_comm(ring0, first, rows, cols, d, S, C):
    SAFE: tl.constexpr = C.ring >= C.n
    r0 = ring0.to(tl.int64)
    tl.store(rows.tail_k + r0 * S.tk + d, first[0])
    tl.store(rows.tail_s + r0 * S.ts + d, first[1])
    if C.n > 1 and C.n <= 8:
        dks, dss = (), ()
        for i in tl.static_range(1, tl.constexpr(C.n)):
            i64 = tl.cast(i, tl.int64)
            dks += (tl.load(rows.key + i64 * S.key + cols[0]),)
            dss += (tl.load(rows.score + i64 * S.score + cols[1]),)
        for i in tl.static_range(1, tl.constexpr(C.n)):
            ri = _ring_slot(ring0, i, C.ring, SAFE).to(tl.int64)
            tl.store(rows.tail_k + ri * S.tk + d, dks[i - 1])
            tl.store(rows.tail_s + ri * S.ts + d, dss[i - 1])
    elif C.n > 8:
        for i in range(1, C.n):
            i64 = tl.cast(i, tl.int64)
            ri = _ring_slot(ring0, i, C.ring, SAFE).to(tl.int64)
            k = tl.load(rows.key + i64 * S.key + cols[0])
            s = tl.load(rows.score + i64 * S.score + cols[1])
            tl.store(rows.tail_k + ri * S.tk + d, k)
            tl.store(rows.tail_s + ri * S.ts + d, s)


@triton.jit
def _compress_pool_comm(pb, pl, st, f0, buf, rows, d, S, C, R: tl.constexpr):
    br = _pos_mod(pb, C.ring)
    SAFE: tl.constexpr = C.ring >= C.pool
    K: tl.constexpr = min(C.pool, 8)
    if R:
        canon = pb.to(tl.int64) - st.to(tl.int64) == -(C.pool - 1)
    rm = tl.full((128,), -float("inf"), tl.float32)
    den = tl.full((128,), 0.0, tl.float32)
    acc = den
    for c0 in tl.static_range(0, tl.constexpr(C.pool), K):
        ks, logs = (), ()
        for j in tl.static_range(min(K, C.pool - c0)):
            sl = c0 + j
            ri = _ring_slot(br, sl, C.ring, SAFE).to(tl.int64)
            if R and sl == C.pool - 1 and canon:
                sk, ss = f0[0], f0[1]
            else:
                sk = tl.load(rows.tail_k + ri * S.tk + d)
                ss = tl.load(rows.tail_s + ri * S.ts + d)
            sa = tl.load(rows.ape + sl * S.ape + d)
            ks += (sk,)
            logs += ((ss.to(tl.float32) + sa.to(tl.float32)) * _LOG2E,)
        cm = logs[0]
        for j in tl.static_range(1, min(K, C.pool - c0)):
            cm = tl.maximum(cm, logs[j])
        cm = tl.maximum(rm, cm) if c0 > 0 else cm
        w0 = tl.exp2(logs[0] - cm)
        cd, cn = w0, ks[0].to(tl.float32) * w0
        for j in tl.static_range(1, min(K, C.pool - c0)):
            w = tl.exp2(logs[j] - cm)
            cd, cn = cd + w, cn + ks[j].to(tl.float32) * w
        a = tl.exp2(rm - cm) if c0 > 0 else 0.0
        den = cd if c0 == 0 else den * a + cd
        acc = cn if c0 == 0 else acc * a + cn
        rm = cm
    _quant_store(acc / den, buf, pl, d, S, C)


@triton.jit(noinline=True)
def _load_plan_comm(op, rp, sp, gp, bp, lp, C):
    g = tl.load(gp) if C.gate else tl.full((), C.n, tl.int32)
    g = tl.minimum(tl.maximum(g, 0), C.n).to(tl.int32) if C.gate else g
    o, r, s = tl.load(op), tl.load(rp).to(tl.int64), tl.load(sp).to(tl.int32)
    return o, r, s, g, tl.load(bp).to(tl.int32), tl.load(lp).to(tl.int64)


@triton.jit
def _kpool_comm_kernel(data, plan, S: tl.constexpr, C: tl.constexpr):
    buf, key, score, tail_k, tail_s, ape = data
    req_p, st_p, base_p, loc_p, out_p, gt_p = plan
    b, d = tl.program_id(0).to(tl.int64), tl.arange(0, 128)
    cols = (d.to(tl.int64) * S.key_col, d.to(tl.int64) * S.score_col)
    kb, sb = key + b * C.n * S.key, score + b * C.n * S.score
    bp, lp = base_p + b * C.limit, loc_p + b * C.limit
    first = (tl.load(kb + cols[0]), tl.load(sb + cols[1]))
    tl.debug_barrier()
    out0, req, st, gate, b0, l0 = _load_plan_comm(
        out_p + b * C.n, req_p + b, st_p + b, gt_p + b, bp, lp, C
    )
    if out0 == 0:
        return
    tk, ts = tail_k + req * S.tk_batch, tail_s + req * S.ts_batch
    rows = _Rows(kb, sb, tk, ts, ape)
    closed = (_pos_mod(st, C.pool) + gate) // C.pool
    _write_drafts_comm(_pos_mod(st, C.ring), first, rows, cols, d, S, C)
    if closed <= 0:
        return
    if C.limit == 1:
        reuse: tl.constexpr = C.direct and C.n == 1
        _compress_pool_comm(b0, l0, st, first, buf, rows, d, S, C, reuse)
    else:
        for p in range(closed):
            pb = b0 if p == 0 else tl.load(bp + p).to(tl.int32)
            pl = l0 if p == 0 else tl.load(lp + p).to(tl.int64)
            _compress_pool_comm(pb, pl, st, first, buf, rows, d, S, C, False)


# --- Wave64 TLE (v1 on gfx936) helpers and main kernel ---


@triton.jit
def _load_plan_tle(p, C, REQ: tl.constexpr):
    a0, a1 = p[0].to(tl.uint64), p[1].to(tl.uint64)
    a2, a3, a4 = p[2].to(tl.uint64), p[3].to(tl.uint64), p[4].to(tl.uint64)
    if REQ:
        addrs = [a0, a1, a2, a3, a4, p[5].to(tl.uint64)]
        out0, req, st, rg, b0, l0 = tl.inline_asm_elementwise(
            _PLAN_ASM[1],
            _PLAN_CONS[1],
            addrs,
            (tl.int64, tl.int64, tl.int32, tl.int32, tl.int32, tl.int64),
            False,
            1,
        )
    else:
        out0, st, rg, b0, l0 = tl.inline_asm_elementwise(
            _PLAN_ASM[0],
            _PLAN_CONS[0],
            [a0, a1, a2, a3, a4],
            (tl.int64, tl.int32, tl.int32, tl.int32, tl.int64),
            False,
            1,
        )
        req = tl.full((), 0, tl.int64)
    gate = tl.minimum(tl.maximum(rg, 0), C.n) if C.gate else C.n
    return out0 != 0, req, st, gate, b0, l0


@triton.jit
def _store_drafts_tle(dks, dss, ring0, rows, c2d, S, C):
    for i in tl.static_range(0, tl.constexpr(C.n)):
        r = _ring_slot(ring0, i, C.ring, True).to(tl.int64)
        tl.store(rows.tail_k + r * S.tk + c2d, dks[i])
        tl.store(rows.tail_s + r * S.ts + c2d, dss[i])


@triton.jit
def _load_pool4(base_ptr, row0, stride: tl.constexpr, c2d, lyt: tl.constexpr):
    p, out = base_ptr + row0 * stride + c2d, ()
    for i in tl.static_range(4):
        out += (_load_tle(p + i * stride, lyt),)
    return out


@triton.jit
def _blend_pool4(h_cnt, h, d, N: tl.constexpr):
    if N == 1:
        return (h[0], h[1], h[2], d[0])
    out = ()
    for j in tl.static_range(4):
        v = d[0]
        for k in tl.static_range(1, min(j + 1, N)):
            v = tl.where(j - h_cnt == k, d[k], v)
        out += (tl.where(h_cnt > j, h[j], v) if j < 3 else v,)
    return out


@triton.jit
def _softmax_pool4(k, s, a):
    l0 = (s[0].to(tl.float32) + a[0].to(tl.float32)) * _LOG2E
    l1 = (s[1].to(tl.float32) + a[1].to(tl.float32)) * _LOG2E
    l2 = (s[2].to(tl.float32) + a[2].to(tl.float32)) * _LOG2E
    l3 = (s[3].to(tl.float32) + a[3].to(tl.float32)) * _LOG2E
    pk = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
    w0, w1 = tl.exp2(l0 - pk), tl.exp2(l1 - pk)
    w2, w3 = tl.exp2(l2 - pk), tl.exp2(l3 - pk)
    acc = tl.fma(k[2].to(tl.float32), w2, k[3].to(tl.float32) * w3)
    acc = tl.fma(k[0].to(tl.float32), w0, tl.fma(k[1].to(tl.float32), w1, acc))
    return _div_rcp(acc, (w0 + w1) + (w2 + w3))


@triton.jit
def _reduce_tle_pool(row0, pb, st, d0, rows, c2d, lyt: tl.constexpr, S, C):
    MASKED: tl.constexpr = C.cw > C.pool or C.pool % C.cw != 0
    M1: tl.constexpr = C.pool != 4 and C.n == 1
    DM: tl.constexpr = 1 if M1 else (2 if C.pool > 4 else 0)
    PURE: tl.constexpr = DM == 2 and C.n >= C.pool
    cs = tle.gpu.set_layout(tl.arange(0, C.cw), tle.gpu.SlicedEncoding(1, lyt))
    pd = pb.to(tl.int64) - st.to(tl.int64)
    br, hc = _pos_mod(pb, C.ring), (-pd).to(tl.int32)
    is_pure = PURE and pd >= 0 and pd + C.pool <= C.n
    is_mix = DM == 2 and pd >= -(C.pool - 1) and pd < 0 and pd + C.pool <= C.n
    rm = tl.full((128,), -float("inf"), tl.float32)
    den = tl.full((128,), 0.0, tl.float32)
    acc = den
    for c0 in tl.static_range(0, tl.constexpr(C.pool), tl.constexpr(C.cw)):
        sl = c0 + cs
        in_p = sl < C.pool
        pm = in_p[:, None] if MASKED else None
        ac = _load_tle(rows.ape + sl[:, None] * S.ape + c2d, lyt, pm)
        if PURE and is_pure:
            dr = (row0 + pd + sl.to(tl.int64))[:, None]
            kc = _load_tle(rows.key + dr * S.key + c2d, lyt, pm)
            sc = _load_tle(rows.score + dr * S.score + c2d, lyt, pm)
        else:
            ri = _ring_slot(br, sl, C.ring, True).to(tl.int64)[:, None]
            tkp = rows.tail_k + ri * S.tk + c2d
            tsp = rows.tail_s + ri * S.ts + c2d
            if DM == 2 and is_mix and c0 + C.cw > C.pool - C.n:
                ih = in_p & (sl < hc)
                idr = in_p & (~ih)
                hm, dm = ih[:, None], idr[:, None]
                dr = (row0 + tl.where(idr, pd + sl.to(tl.int64), 0))[:, None]
                dk = _load_tle(rows.key + dr * S.key + c2d, lyt, dm)
                ds = _load_tle(rows.score + dr * S.score + c2d, lyt, dm)
                kc = tl.where(hm, _load_tle(tkp, lyt, hm), dk)
                sc = tl.where(hm, _load_tle(tsp, lyt, hm), ds)
            elif DM == 1 and c0 + C.cw >= C.pool:
                il = (sl == C.pool - 1) & (pd == -(C.pool - 1))
                hm = (in_p & (~il))[:, None]
                kc = tl.where(il[:, None], d0[0], _load_tle(tkp, lyt, hm))
                sc = tl.where(il[:, None], d0[1], _load_tle(tsp, lyt, hm))
            else:
                kc, sc = _load_tle(tkp, lyt, pm), _load_tle(tsp, lyt, pm)
        logs = (sc.to(tl.float32) + ac.to(tl.float32)) * _LOG2E
        logs = tl.where(in_p[:, None], logs, -float("inf")) if MASKED else logs
        cm = tl.max(logs, axis=0)
        cm = tl.maximum(rm, cm) if c0 > 0 else cm
        w = tl.exp2(logs - cm[None, :])
        cd, cn = tl.sum(w, axis=0), tl.sum(kc.to(tl.float32) * w, axis=0)
        a = tl.exp2(rm - cm) if c0 > 0 else 0.0
        acc = cn if c0 == 0 else acc * a + cn
        den = cd if c0 == 0 else den * a + cd
        rm = cm
    return _div_rcp(acc, den)


@triton.jit
def _kpool_write_tail_and_maybe_compress_tle_kernel(
    data, plan, S: tl.constexpr, C: tl.constexpr
):
    buf, key, score, tail_k, tail_s, ape = data
    req_p, st_p, base_p, loc_p, out_p, gt_p = plan
    SPLIT: tl.constexpr = C.pool == 4 and (C.limit == 2 or C.limit == 3)
    lyt: tl.constexpr = tle.gpu.BlockEncoding((1, 2), (1, 64), (1, 1), (1, 0))
    se: tl.constexpr = tle.gpu.SlicedEncoding(0, lyt)
    cols = tle.gpu.set_layout(tl.arange(0, 128), se)
    c2d, b = cols[None, :], tl.program_id(0).to(tl.int64)
    row0 = b * C.n
    os_, ss, gs = out_p + row0, st_p + b, gt_p + b
    bp, lp = base_p + b * C.limit, loc_p + b * C.limit
    # 1. Concurrent pure-draft workers (pid_y > 0) for P=4, limit in {2, 3}.
    if SPLIT:
        wid = tl.program_id(1)
        if wid > 0:
            ptrs = (os_, ss, gs, bp + wid, lp + wid)
            ok, _, wst, wg, wb, wl = _load_plan_tle(ptrs, C, False)
            wd = wb.to(tl.int64) - wst.to(tl.int64)
            skip = (not ok) or wid >= (_pos_mod(wst, 4) + wg) // 4
            if skip or wd < 0 or wd + 4 > C.n:
                return
            wk = _load_pool4(key, row0 + wd, S.key, c2d, lyt)
            ws = _load_pool4(score, row0 + wd, S.score, c2d, lyt)
            wa = _load_pool4(ape, 0, S.ape, c2d, lyt)
            _quant_store(_softmax_pool4(wk, ws, wa), buf, wl, cols, S, C, lyt)
            return
    # 2. Primary wave: single SMEM burst + parallel draft loads + fast exit.
    ptrs = (os_, req_p + b, ss, gs, bp, lp)
    ok, req, st, gate, b0, l0 = _load_plan_tle(ptrs, C, True)
    if not ok:
        return
    tk, ts = tail_k + req * S.tk_batch, tail_s + req * S.ts_batch
    rows = _Rows(key, score, tk, ts, ape)
    r0, closed = _pos_mod(st, C.ring), (_pos_mod(st, C.pool) + gate) // C.pool
    dks, dss = (), ()
    for i in tl.static_range(0, tl.constexpr(C.n)):
        dks += (_load_tle(key + (row0 + i) * S.key + c2d, lyt),)
        dss += (_load_tle(score + (row0 + i) * S.score + c2d, lyt),)
    if closed <= 0:
        _store_drafts_tle(dks, dss, r0, rows, c2d, S, C)
        return
    # 3. Fast P=4 canonical path: overlap history + APE loads, zero readback.
    p0_done, d0 = False, b0.to(tl.int64) - st.to(tl.int64)
    if C.pool == 4 and d0 >= -3 and d0 <= 0 and d0 + 4 <= C.n:
        p0_done = True
        hc, br = (-d0).to(tl.int32), _pos_mod(b0, C.ring)
        ape4, hk, hs = _load_pool4(ape, 0, S.ape, c2d, lyt), (), ()
        for j in tl.static_range(3):
            rj = br if j == 0 else _ring_slot(br, j, C.ring, True)
            rj64 = rj.to(tl.int64)
            mj = None if C.n == 1 else tl.full((1, 128), hc > j, tl.int1)
            hk += (_load_tle(rows.tail_k + rj64 * S.tk + c2d, lyt, mj),)
            hs += (_load_tle(rows.tail_s + rj64 * S.ts + c2d, lyt, mj),)
        _store_drafts_tle(dks, dss, r0, rows, c2d, S, C)
        rk, rs = _blend_pool4(hc, hk, dks, C.n), _blend_pool4(hc, hs, dss, C.n)
        _quant_store(_softmax_pool4(rk, rs, ape4), buf, l0, cols, S, C, lyt)
        if C.limit == 1:
            return
    # 4. General P != 4 and non-canonical fallback pools.
    canon_s1 = C.pool != 4 and C.n == 1 and d0 == -(C.pool - 1)
    if (not p0_done) and (not canon_s1):
        _store_drafts_tle(dks, dss, r0, rows, c2d, S, C)
    first = (dks[0], dss[0])
    for pi in range(C.limit):
        if (pi < closed) and ((not p0_done) or (pi > 0)):
            pb = b0 if pi == 0 else tl.load(bp + pi).to(tl.int32)
            pl = l0 if pi == 0 else tl.load(lp + pi).to(tl.int64)
            cd = pb.to(tl.int64) - st.to(tl.int64)
            if (not SPLIT) or pi == 0 or cd < 0 or cd + 4 > C.n:
                pooled = _reduce_tle_pool(
                    row0, pb, st, first, rows, c2d, lyt, S, C
                )
                if canon_s1:
                    _store_drafts_tle(dks, dss, r0, rows, c2d, S, C)
                _quant_store(pooled[None, :], buf, pl, cols, S, C, lyt)


# --- Host entry point ---


def kpool_write_tail_and_maybe_compress(
    pool,
    buf: torch.Tensor,
    key: torch.Tensor,
    score: torch.Tensor,
    tail_k: torch.Tensor,
    tail_score: torch.Tensor,
    ape: torch.Tensor,
    req_pool_indices: torch.Tensor,
    write_start: torch.Tensor,
    tail_logical_start: torch.Tensor,
    write_loc: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_draft_tokens: int,
    round_scale: bool,
    effective_n_per_batch: Optional[torch.Tensor] = None,
) -> None:
    """Store all drafts in the tail ring and compress newly closed pools."""
    if key.shape[0] and not _supports_device(key.get_device()):
        return _generic(*locals().values())
    if os.environ.get("SGLANG_KPOOL_CALL_LOG"):
        _log_kpool_wrapper_call(_generic.__name__, **locals())
    if not key.shape[0]:
        return
    ps, n = pool.index_kpool, num_draft_tokens
    bs, lim = key.shape[0] // n, (n + ps - 1) // ps
    ring, gated = tail_k.shape[1], effective_n_per_batch is not None
    eff = effective_n_per_batch if gated else write_start
    data = (buf, key, score, tail_k, tail_score, ape)
    p = (
        req_pool_indices,
        write_start,
        tail_logical_start,
        write_loc,
        out_cache_loc,
        eff,
    )
    ks, ss = key.stride(), score.stride()
    tk, ts = tail_k.stride()[:2], tail_score.stride()[:2]
    strides = _Strides(buf.stride(0), *ks, *ss, *tk, *ts, ape.stride(0))
    direct = (
        ring >= ps + n - 1
        and key.dtype == tail_k.dtype
        and score.dtype == tail_score.dtype
        and ks[1] == ss[1] == 1
    )
    cw = 16 if ps > 8 and n == 1 else min(1 << (ps - 1).bit_length(), 8)
    spp = pool.slots_per_page
    shape = _Shape(ring, ps, n, lim, spp, round_scale, gated, direct, cw)
    i64 = p[0].dtype == p[3].dtype == p[4].dtype == torch.int64
    i32 = p[1].dtype == p[2].dtype == p[5].dtype == torch.int32
    tle_ok = (
        _selected_version == "v1"
        and direct
        and n <= 16
        and i64
        and i32
        and _supports_tle_device(key.get_device())
    )
    kern = (
        _kpool_write_tail_and_maybe_compress_tle_kernel
        if tle_ok
        else _kpool_comm_kernel
    )
    grid = (bs, lim) if tle_ok and ps == 4 and lim in (2, 3) else (bs,)
    kern[grid](data, p, strides, shape, num_warps=1)


__all__ = ["kpool_write_tail_and_maybe_compress"]

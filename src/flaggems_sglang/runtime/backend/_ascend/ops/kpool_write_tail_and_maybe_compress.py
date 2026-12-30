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

"""Ascend K-pool tail updates and INT8 compression (v1 default, v0 Triton)."""

import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.runtime.driver as driver

from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY

_selected_version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _selected_version not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_selected_version!r}"
    )

_INV_SQRT_128 = tl.constexpr(0.08838834764831845)
_INV_127 = tl.constexpr(1.0 / 127.0)


# --- Ascend910B CANN vector microkernels (v1 only) --------------------------


_HAS_A2 = False
if _selected_version == "v1":
    try:
        from triton.experimental.tle.language import dsa
    except ImportError as err:
        raise ImportError(
            "GET_FLAGGEMS_VERSION=v1 requires Triton TLE with Ascend DSA"
        ) from err
    try:
        from triton.experimental.tle.language import raw
        from triton.experimental.tle.language.dsa import ascend as ascend_dsa
        from triton.experimental.tle.raw import dialect

        _SRC = Path(__file__).with_suffix(".cpp")
        _PV = {"core": "vector", "pipe": "PIPE_V"}

        def _cop(n):
            return dialect(
                name="cann", file=_SRC, extern_func_name=n, pipeline=_PV
            )(lambda *a, **kw: None)

        _init_op = _cop("kpool_init_off768")
        _rqr, _rqn = _cop("kpool_rq_r"), _cop("kpool_rq_n")
        _p4r, _p4n = _cop("kpool_p4g1_r"), _cop("kpool_p4g1_n")
        _p42r, _p42n = _cop("kpool_p4g2_r"), _cop("kpool_p4g2_n")
        _p8r, _p8n = _cop("kpool_p8g1_r"), _cop("kpool_p8g1_n")
        _p16r, _p16n = _cop("kpool_p16g1_r"), _cop("kpool_p16g1_n")
        _HAS_A2 = True
    except (ImportError, ValueError):
        pass


# --- Host utilities and shared Triton primitives ---------------------------


@lru_cache(None)
def _has_a2_hw(dev: int) -> bool:
    return _HAS_A2 and torch.npu.get_device_name(dev).startswith("Ascend910B")


@lru_cache(None)
def _num_vcores(dev: int) -> int:
    try:
        props = driver.active.utils.get_device_properties(dev)
        return int(props.get("num_vectorcore", 0) or 0) or 40
    except (AttributeError, RuntimeError):
        return 40


@triton.jit
def _hadamard(size: tl.constexpr, scale: tl.constexpr):
    i = tl.arange(0, size)
    p = i[:, None] & i[None, :]
    p = (p ^ (p >> 1) ^ ((p ^ (p >> 1)) >> 2)) & 1
    return tl.where(p == 0, scale, -scale)


@triton.jit
def _write_slot(buf, bf32, loc, q, s, SLOTS: tl.constexpr, PB: tl.constexpr):
    page = loc // SLOTS
    slot, pb = loc - page * SLOTS, page * PB
    tl.store(buf + pb + slot * 128 + tl.arange(0, 128), q)
    if bf32 is not None:
        tl.store(bf32 + page * (PB // 4) + SLOTS * 32 + slot, s)
    else:
        u32, bo = s.to(tl.uint32, bitcast=True), tl.arange(0, 4)
        so = pb + SLOTS * 128 + slot * 4 + bo
        tl.store(buf + so, ((u32 >> (bo * 8)) & 0xFF).to(tl.uint8))


@triton.jit
def _accepted(eff_lens, b, D: tl.constexpr):
    if eff_lens is not None:
        return tl.minimum(tl.maximum(tl.load(eff_lens + b).to(tl.int32), 0), D)
    return D


# --- v1 TLE / CANN wrappers (guarded so v0 compiles cleanly without TLE) ---

if _selected_version == "v1":

    @triton.jit
    def _ub(n: tl.constexpr, dt: tl.constexpr):
        return dsa.to_tensor(dsa.alloc([n], dt, ascend_dsa.UB))

    @triton.jit
    def _rows(mat, r0, nr: tl.constexpr):
        return dsa.extract_slice(mat, (r0, 0), (nr, 128), (1, 1))

    @triton.jit
    def _splice_p4(old, dr, oc):
        o = tl.reshape(old, (4, 128))
        if oc == 1:
            r = dsa.insert_slice(o, _rows(dr, 0, 3), (1, 0), (3, 128), (1, 1))
        elif oc == 2:
            r = dsa.insert_slice(o, _rows(dr, 0, 2), (2, 0), (2, 128), (1, 1))
        else:
            r = dsa.insert_slice(o, _rows(dr, 0, 1), (3, 0), (1, 128), (1, 1))
        return tl.reshape(r, (512,))

    @triton.jit
    def _rq_a2(x, off, RS: tl.constexpr):
        ws = _ub(512, tl.float32)
        a = [x, off, _ub(128, tl.uint8), _ub(8, tl.float32), ws]
        if RS:
            q, sv, _ = raw.call(_rqr, a, output_indices=[2, 3, 4])
        else:
            q, sv, _ = raw.call(_rqn, a, output_indices=[2, 3, 4])
        return q, dsa.extract_element(sv, (0,))

    @triton.jit
    def _pool_g1_a2(kf, sf, bf, off, P: tl.constexpr, RS: tl.constexpr):
        ws = _ub(P * 320 + 128, tl.float32)
        a = [kf, sf, bf, off, _ub(128, tl.uint8), _ub(8, tl.float32), ws]
        if P == 4 and RS:
            q, sv, _ = raw.call(_p4r, a, output_indices=[4, 5, 6])
        elif P == 4:
            q, sv, _ = raw.call(_p4n, a, output_indices=[4, 5, 6])
        elif P == 8 and RS:
            q, sv, _ = raw.call(_p8r, a, output_indices=[4, 5, 6])
        elif P == 8:
            q, sv, _ = raw.call(_p8n, a, output_indices=[4, 5, 6])
        elif RS:
            q, sv, _ = raw.call(_p16r, a, output_indices=[4, 5, 6])
        else:
            q, sv, _ = raw.call(_p16n, a, output_indices=[4, 5, 6])
        return q, dsa.extract_element(sv, (0,))

    @triton.jit
    def _p4g2_a2(k2, s2, bf, off, RS: tl.constexpr):
        ws = _ub(2816, tl.float32)
        a = [k2, s2, bf, off, _ub(256, tl.uint8), _ub(8, tl.float32), ws]
        if RS:
            q2, sv, _ = raw.call(_p42r, a, output_indices=[4, 5, 6])
        else:
            q2, sv, _ = raw.call(_p42n, a, output_indices=[4, 5, 6])
        q0 = dsa.extract_slice(q2, (0,), (128,), (1,))
        q1 = dsa.extract_slice(q2, (128,), (128,), (1,))
        s0, s1 = dsa.extract_element(sv, (0,)), dsa.extract_element(sv, (1,))
        return q0, s0, q1, s1

else:
    _ub = _rows = _splice_p4 = _rq_a2 = _pool_g1_a2 = _p4g2_a2 = None


# --- Tail-ring I/O and pool compression helpers ----------------------------


@triton.jit
def _copy_span(kp, sp, tk, ts, n, CBLK: tl.constexpr, FULL: tl.constexpr):
    o = tl.arange(0, CBLK)
    if FULL:
        k = tl.load(kp + o).to(tk.dtype.element_ty)
        s = tl.load(sp + o).to(ts.dtype.element_ty)
        tl.store(tk + o, k)
        tl.store(ts + o, s)
    else:
        v = o < n
        k = tl.load(kp + o, v, 0).to(tk.dtype.element_ty)
        s = tl.load(sp + o, v, 0).to(ts.dtype.element_ty)
        tl.store(tk + o, k, v)
        tl.store(ts + o, s, v)


@triton.jit
def _load_pool(
    tk,
    ts,
    ls,
    P: tl.constexpr,
    RING: tl.constexpr,
    TKS: tl.constexpr = 128,
    TSS: tl.constexpr = 128,
    FLAT: tl.constexpr = False,
):
    BP: tl.constexpr = triton.next_power_of_2(P)
    ss = ls % RING
    if P == BP and TKS == 128 and TSS == 128 and ss + P <= RING:
        lin, bo = tl.arange(0, BP * 128), ss * 128
        k, s = tl.load(tk + bo + lin), tl.load(ts + bo + lin)
        if not FLAT:
            k, s = tl.reshape(k, (BP, 128)), tl.reshape(s, (BP, 128))
    else:
        sl = ss + tl.arange(0, BP)
        sl = tl.where(sl >= RING, sl - RING, sl) if BP <= RING else sl % RING
        ch = tl.arange(0, 128)[None, :]
        k = tl.load(tk + sl[:, None] * TKS + ch)
        s = tl.load(ts + sl[:, None] * TSS + ch)
        if FLAT:
            k, s = tl.reshape(k, (BP * 128,)), tl.reshape(s, (BP * 128,))
    return k, s


@triton.jit
def _init_state(ape, P: tl.constexpr, BS: tl.constexpr, A2: tl.constexpr):
    BP: tl.constexpr = triton.next_power_of_2(P)
    r, c = tl.arange(0, BP)[:, None], tl.arange(0, 128)[None, :]
    b = tl.load(ape + r * BS + c, r < P, 0).to(tl.float32)
    if A2 >= 1:
        idx = (tl.arange(0, 256) * 4).to(tl.int32)
        off = raw.call(
            _init_op, [idx, _ub(768, tl.uint32)], output_indices=[1]
        )
        return b, off, 0
    else:
        return b, _hadamard(8, _INV_SQRT_128), _hadamard(16, 1.0)


@triton.jit
def _qpool(
    k, s, b, a0, a1, P: tl.constexpr, RS: tl.constexpr, A2: tl.constexpr
):
    if A2 == 2:
        kf, sf = tl.reshape(k, (P * 128,)), tl.reshape(s, (P * 128,))
        return _pool_g1_a2(kf, sf, tl.reshape(b, (P * 128,)), a0, P, RS)
    else:
        BP: tl.constexpr = triton.next_power_of_2(P)
        lg = s.to(tl.float32) + b
        if P < BP:
            m = tl.arange(0, BP)[:, None] < P
            lg, k = tl.where(m, lg, float("-inf")), tl.where(m, k, 0.0)
        w = tl.exp(lg - tl.max(lg, 0)[None, :])
        pooled = tl.sum(k.to(tl.float32) * w, 0) / tl.sum(w, 0)
        if A2 == 1:
            return _rq_a2(pooled, a0, RS)
        else:
            m2 = tl.reshape(pooled.to(tl.bfloat16).to(tl.float32), (8, 16))
            r = tl.sum(a0[:, :, None] * m2[None, :, :], axis=1)
            rot = tl.reshape(
                tl.sum(r[:, None, :] * a1[None, :, :], axis=2), (128,)
            )
            rot = rot.to(tl.bfloat16).to(tl.float32)
            sc = tl.maximum(tl.max(tl.abs(rot), axis=0), 1e-4) * _INV_127
            if RS:
                sb = (sc.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000
                sc = sb.to(tl.float32, bitcast=True)
                inv = (0x7F000000 - sb).to(tl.float32, bitcast=True)
                v = tl.clamp(rot * inv, -127.0, 127.0)
            else:
                v = tl.clamp(rot / sc, -127.0, 127.0)
            q = (v + tl.where(v >= 0, 0.5, -0.5)).to(tl.int8)
            return q.to(tl.uint8, bitcast=True), sc


# --- Unified persistent / single-request kernel and entrypoint -------------


@triton.jit
def _kpool_kernel(
    buf,
    bf32,
    key,
    score,
    tk,
    ts,
    ape,
    req_ids,
    w_starts,
    l_starts,
    w_locs,
    ocl,
    eff_lens,
    num_b,
    D: tl.constexpr,
    P: tl.constexpr,
    RING: tl.constexpr,
    CAP: tl.constexpr,
    SLOTS: tl.constexpr,
    PB: tl.constexpr,
    RS: tl.constexpr,
    A2: tl.constexpr,
    MODE: tl.constexpr,
    DENSE: tl.constexpr,
    KS: tl.constexpr,
    SS: tl.constexpr,
    KR: tl.constexpr,
    TKS: tl.constexpr,
    SR: tl.constexpr,
    TSS: tl.constexpr,
    BS: tl.constexpr,
):
    # MODE: 0=single-req, 1=persist-general, 2=persist-decode, 3=persist-p4.
    BP: tl.constexpr = triton.next_power_of_2(P)
    CROWS: tl.constexpr = triton.next_power_of_2(D)
    CBLK: tl.constexpr = CROWS * 128
    POW2D: tl.constexpr = D == CROWS

    pid = tl.program_id(0)
    if MODE > 0:
        np_ = tl.num_programs(0)
        per = num_b // np_
        rem = num_b - per * np_
        fb = pid * per + tl.minimum(pid, rem)
        bc = per + (pid < rem).to(tl.int32)
        bias, a0, a1 = _init_state(ape, P, BS, A2)
    else:
        fb, bc = pid, 1

    if MODE == 2:
        # Persistent decode: 32-row contiguous burst + pre-store tail read.
        for cs in range(0, bc, 32):
            cn, bb = tl.minimum(32, bc - cs), fb + cs
            co = tl.arange(0, 32 * 128)
            cm = co < cn * 128
            kc = tl.load(key + bb * 128 + co, cm, 0).to(tk.dtype.element_ty)
            sc = tl.load(score + bb * 128 + co, cm, 0).to(ts.dtype.element_ty)
            kc, sc = tl.reshape(kc, (32, 128)), tl.reshape(sc, (32, 128))
            for i in range(cn):
                b = bb + i
                if tl.load(ocl + b) != 0:
                    req = tl.load(req_ids + b).to(tl.int64)
                    st = tl.load(w_starts + b).to(tl.int32)
                    rk, rs = tk + req * KR, ts + req * SR
                    off = (st % RING) * 128 + tl.arange(0, 128)
                    dk, ds = _rows(kc, i, 1), _rows(sc, i, 1)
                    dkf, dsf = tl.reshape(dk, (128,)), tl.reshape(ds, (128,))
                    if (st + _accepted(eff_lens, b, 1)) // P - st // P > 0:
                        ls = tl.load(l_starts + b).to(tl.int32)
                        loc = tl.load(w_locs + b).to(tl.int64)
                        if st - ls == P - 1:
                            ok, os_ = _load_pool(rk, rs, ls, P, RING)
                            tl.store(rk + off, dkf)
                            tl.store(rs + off, dsf)
                            mo = tl.arange(0, BP)[:, None] < P - 1
                            pk = tl.where(mo, ok, dk)
                            ps = tl.where(mo, os_, ds)
                        else:
                            tl.store(rk + off, dkf)
                            tl.store(rs + off, dsf)
                            pk, ps = _load_pool(rk, rs, ls, P, RING)
                        q, sv = _qpool(pk, ps, bias, a0, a1, P, RS, A2)
                        _write_slot(buf, bf32, loc, q, sv, SLOTS, PB)
                    else:
                        tl.store(rk + off, dkf)
                        tl.store(rs + off, dsf)
    elif MODE == 3:
        # Persistent bf16 P=4 verify: UB draft bypass + zero-staging G=2.
        bf = tl.reshape(bias, (512,))
        for idx in range(bc):
            b = fb + idx
            tok = b * D
            if tl.load(ocl + tok) != 0:
                req = tl.load(req_ids + b).to(tl.int64)
                st = tl.load(w_starts + b).to(tl.int32)
                rk, rs, fsl = tk + req * KR, ts + req * SR, st % RING
                cl = (st + _accepted(eff_lens, b, D)) // 4 - st // 4
                do = tl.arange(0, CBLK)
                kp, sp = key + tok * 128 + do, score + tok * 128 + do
                if POW2D:
                    dkf = tl.load(kp).to(tl.bfloat16)
                    dsf = tl.load(sp).to(tl.bfloat16)
                else:
                    dm = do < D * 128
                    dkf = tl.load(kp, dm, 0).to(tl.bfloat16)
                    dsf = tl.load(sp, dm, 0).to(tl.bfloat16)
                dk2 = tl.reshape(dkf, (CROWS, 128))
                ds2 = tl.reshape(dsf, (CROWS, 128))
                p0_done = 0
                p0_k = tl.zeros((512,), dtype=tl.bfloat16)
                p0_s = tl.zeros((512,), dtype=tl.bfloat16)
                if cl > 0:
                    ls0 = tl.load(l_starts + b * CAP).to(tl.int32)
                    oc = st - ls0
                    if oc > 0 and oc < 4 and ls0 + 4 <= st + D:
                        ok, os_ = _load_pool(rk, rs, ls0, 4, RING, FLAT=1)
                        p0_k = _splice_p4(ok, dk2, oc)
                        p0_s = _splice_p4(os_, ds2, oc)
                        p0_done = 1
                if fsl + D <= RING:
                    if POW2D:
                        tl.store(rk + fsl * 128 + do, dkf)
                        tl.store(rs + fsl * 128 + do, dsf)
                    else:
                        tl.store(rk + fsl * 128 + do, dkf, do < D * 128)
                        tl.store(rs + fsl * 128 + do, dsf, do < D * 128)
                else:
                    cnt = (RING - fsl) * 128
                    m0 = do < cnt
                    tl.store(rk + fsl * 128 + do, dkf, m0)
                    tl.store(rs + fsl * 128 + do, dsf, m0)
                    k2p, s2p = key + tok * 128 + cnt, score + tok * 128 + cnt
                    _copy_span(k2p, s2p, rk, rs, D * 128 - cnt, CBLK, False)
                if cl > 0:
                    pc = 1 if CAP == 1 else tl.minimum(cl, CAP)
                    if p0_done == 1:
                        loc0 = tl.load(w_locs + b * CAP).to(tl.int64)
                        q0, v0 = _pool_g1_a2(p0_k, p0_s, bf, a0, 4, RS)
                        _write_slot(buf, bf32, loc0, q0, v0, SLOTS, PB)
                    pidx = p0_done
                    while pidx < pc:
                        pl = b * CAP + pidx
                        ls = tl.load(l_starts + pl).to(tl.int32)
                        loc = tl.load(w_locs + pl).to(tl.int64)
                        d0, paired = ls - st, 0
                        if (
                            D >= 8
                            and pidx + 1 < pc
                            and d0 >= 0
                            and d0 + 8 <= D
                        ):
                            ls_n = tl.load(l_starts + pl + 1).to(tl.int32)
                            if ls_n == ls + 4:
                                l_n = tl.load(w_locs + pl + 1).to(tl.int64)
                                k2 = tl.reshape(_rows(dk2, d0, 8), (1024,))
                                s2 = tl.reshape(_rows(ds2, d0, 8), (1024,))
                                q0, v0, q1, v1 = _p4g2_a2(k2, s2, bf, a0, RS)
                                _write_slot(buf, bf32, loc, q0, v0, SLOTS, PB)
                                _write_slot(buf, bf32, l_n, q1, v1, SLOTS, PB)
                                pidx, paired = pidx + 2, 1
                        if paired == 0:
                            if D >= 4 and d0 >= 0 and d0 + 4 <= D:
                                pk = tl.reshape(_rows(dk2, d0, 4), (512,))
                                ps = tl.reshape(_rows(ds2, d0, 4), (512,))
                            else:
                                pk, ps = _load_pool(
                                    rk, rs, ls, 4, RING, FLAT=1
                                )
                            q, sv = _pool_g1_a2(pk, ps, bf, a0, 4, RS)
                            _write_slot(buf, bf32, loc, q, sv, SLOTS, PB)
                            pidx += 1
    else:
        for idx in range(bc):
            b = fb + idx
            tok = b * D
            if tl.load(ocl + tok) != 0:
                req = tl.load(req_ids + b).to(tl.int64)
                st = tl.load(w_starts + b).to(tl.int32)
                rk, rs, fsl = tk + req * KR, ts + req * SR, st % RING
                kp, sp = key + tok * KS, score + tok * SS
                if DENSE:
                    tk0, ts0 = rk + fsl * 128, rs + fsl * 128
                    if D == 1 or fsl + D <= RING:
                        _copy_span(kp, sp, tk0, ts0, D * 128, CBLK, POW2D)
                    else:
                        c = (RING - fsl) * 128
                        _copy_span(kp, sp, tk0, ts0, c, CBLK, False)
                        k2, s2 = kp + c, sp + c
                        _copy_span(k2, s2, rk, rs, D * 128 - c, CBLK, False)
                else:
                    ch = tl.arange(0, 128)
                    for d in range(D):
                        sl = (fsl + d) % RING
                        k = tl.load(kp + d * KS + ch)
                        s = tl.load(sp + d * SS + ch)
                        tl.store(rk + sl * TKS + ch, k)
                        tl.store(rs + sl * TSS + ch, s)
                cl = (st + _accepted(eff_lens, b, D)) // P - st // P
                if cl > 0:
                    if MODE == 0:
                        bias, a0, a1 = _init_state(ape, P, BS, A2)
                    pc = 1 if CAP == 1 else tl.minimum(cl, CAP)
                    for pidx in range(pc):
                        pl = b * CAP + pidx
                        ls = tl.load(l_starts + pl).to(tl.int32)
                        loc = tl.load(w_locs + pl).to(tl.int64)
                        pk, ps = _load_pool(rk, rs, ls, P, RING, TKS, TSS)
                        q, sv = _qpool(pk, ps, bias, a0, a1, P, RS, A2)
                        _write_slot(buf, bf32, loc, q, sv, SLOTS, PB)


def _make_entrypoint(name, *, use_tle):
    def write_tail(
        pool,
        buf,
        key,
        score,
        tail_k,
        tail_score,
        ape,
        req_pool_indices,
        write_start,
        tail_logical_start,
        write_loc,
        out_cache_loc,
        num_draft_tokens,
        round_scale,
        effective_n_per_batch=None,
    ):
        """Update the tail ring and write closed pools into buf in place."""
        if use_tle and _selected_version != "v1":
            raise RuntimeError("Set GET_FLAGGEMS_VERSION=v1 before importing")
        if key.numel() == 0:
            return
        key = key if key.stride(1) == 1 else key.contiguous()
        score = score if score.stride(1) == 1 else score.contiguous()
        ape = ape if ape.stride(1) == 1 else ape.contiguous()
        d, p_size = int(num_draft_tokens), int(pool.index_kpool)
        ring, batch = tail_k.size(1), key.size(0) // d
        dev = buf.device.index or 0
        grid = min(batch, _num_vcores(dev))
        persist, cap = batch > grid, max(1, write_loc.numel() // batch)
        ks, ss = key.stride(0), score.stride(0)
        tks, tss = tail_k.stride(1), tail_score.stride(1)
        dense = d <= 16 and d <= ring and ks == ss == tks == tss == 128
        a2 = 0
        if use_tle and _has_a2_hw(dev):
            bf16 = tail_k.dtype == tail_score.dtype == torch.bfloat16
            a2 = 2 if (bf16 and p_size in (4, 8, 16)) else 1
        mode = 1 if persist else 0
        if persist and a2 >= 1 and dense:
            pow2_p = (p_size & (p_size - 1)) == 0
            if d == 1 and pow2_p and p_size <= ring and cap == 1:
                mode = 2
            elif a2 == 2 and d >= 2 and p_size == 4 and p_size - 1 + d <= ring:
                mode = 3
        bits = (
            buf.size(1) | buf.stride(0) | buf.storage_offset() | buf.data_ptr()
        )
        ok32 = (persist or grid <= 16) and buf.stride(1) == 1 and not bits & 3
        bf32 = buf.view(torch.float32) if ok32 else None
        _kpool_kernel[(grid,)](
            buf,
            bf32,
            key,
            score,
            tail_k,
            tail_score,
            ape,
            req_pool_indices,
            write_start,
            tail_logical_start,
            write_loc,
            out_cache_loc,
            effective_n_per_batch,
            batch,
            D=d,
            P=p_size,
            RING=ring,
            CAP=cap,
            SLOTS=int(pool.slots_per_page),
            PB=buf.stride(0),
            RS=bool(round_scale),
            A2=a2,
            MODE=mode,
            DENSE=dense,
            KS=ks,
            SS=ss,
            KR=tail_k.stride(0),
            TKS=tks,
            SR=tail_score.stride(0),
            TSS=tss,
            BS=ape.stride(0),
            **DISABLE_AUTO_BLOCKIFY,
        )

    write_tail.__name__ = write_tail.__qualname__ = name
    return write_tail


_kpool_write_tail_and_maybe_compress_v0 = _make_entrypoint(
    "_kpool_write_tail_and_maybe_compress_v0", use_tle=False
)
kpool_write_tail_and_maybe_compress_v1 = _make_entrypoint(
    "kpool_write_tail_and_maybe_compress_v1", use_tle=True
)
kpool_write_tail_and_maybe_compress = (
    _kpool_write_tail_and_maybe_compress_v0
    if _selected_version == "v0"
    else kpool_write_tail_and_maybe_compress_v1
)
__all__ = ["kpool_write_tail_and_maybe_compress"]

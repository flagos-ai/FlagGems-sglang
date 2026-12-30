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

"""Ascend KDA replay with Triton v0 and TLE v1."""

from __future__ import annotations

import math
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )

_MAX_FAST_KEY, _MAX_WIDE_KEY, _WIDE_K_ROWS = 128, 16384, 4
_MAX_I32, _DEFAULT_VECTOR_CORES = (1 << 31) - 1, 40
_META_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_RAW_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_OPTS = dict(
    num_warps=1,
    num_stages=1,
    multibuffer=False,
    sync_solver=False,
    enable_reduce_sum_strength=False,
    optimize_dynamic_offset=True,
    unit_flag=True,
)
_RUNTIME_ARGS = (
    "state values keys gates betas indices accepts tracks steps tasks "
    "layers_hv slots hv ratio window v k nid norm "
    "i0 i1 i2 i3 sl vl kl gl bl ss vs ks gs bs"
).split()
_jit = triton.jit(
    do_not_specialize=_RUNTIME_ARGS,
    do_not_specialize_on_alignment=_RUNTIME_ARGS,
)


@triton.jit
def _load_idx(ptr, req, stride):
    off = req if stride is None else req * stride
    return tl.load(ptr + off).to(tl.int64)


@triton.jit
def _track(trk, stp, r, i2, i3, s, ns, nid, cnt):
    dst, snap = s, tl.full((), -1, tl.int32)
    if trk is not None:
        d, st = _load_idx(trk, r, i2), _load_idx(stp, r, i3)
        ok = (
            (d >= 0) & (d > nid) & (d < ns) & (d != s) & (st >= 0) & (st < cnt)
        )
        dst, snap = tl.where(ok, d, s), tl.where(ok, st.to(tl.int32), snap)
    return dst, snap


@triton.jit
def _proj_tree(prod, rows: tl.constexpr, width: tl.constexpr):
    acc = prod
    if width == 128:
        acc = tl.sum(acc.reshape(rows, 2, 64), axis=1)
    if width >= 64:
        acc = tl.sum(acc.reshape(rows, 2, 32), axis=1)
    if width >= 32:
        acc = tl.sum(acc.reshape(rows, 2, 16), axis=1)
    return tl.sum(tl.trans(acc), axis=0)


@triton.jit
def _load_tile(p, off, msk, R: tl.constexpr, W: tl.constexpr, E: tl.constexpr):
    raw = tl.load(p + off) if E else tl.load(p + off, msk, 0.0)
    return raw.reshape(R, W)


@triton.jit
def _store_rows(dst, tile, off, msk, E: tl.constexpr):
    if E:
        tl.store(dst + off, tile.reshape(off.shape))
    else:
        tl.store(dst + off, tile.reshape(off.shape), msk)


@triton.jit
def _save_snap(dst, tile, off, msk, hit, E: tl.constexpr):
    if dst is not None:
        if hit:
            _store_rows(dst, tile, off, msk, E)


@triton.jit
def _bitrev(idx, num_chunks):
    """Reverse the chunk index bits for up to 128 chunks."""
    rev, cur, bit = idx & 0, idx, num_chunks >> 1
    for _ in tl.static_range(8):
        active = bit > 0
        rev = tl.where(active, (rev << 1) | (cur & 1), rev)
        cur = tl.where(active, cur >> 1, cur)
        bit = bit >> 1
    return rev


@triton.jit
def _fold_level(idx, cur, carry, span: tl.constexpr):
    mask: tl.constexpr = 2 * span - 1
    cur = tl.where((idx & mask) == mask, carry + cur, cur)
    carry = tl.where((idx & mask) == (span - 1), cur, carry)
    return cur, carry


@triton.jit
def _carry_fold(idx, val, c0, c1, c2, c3, c4, c5, c6):
    """Reduce bit-reversed chunks using a seven-level carry tree."""
    cur, c0 = _fold_level(idx, val, c0, 1)
    cur, c1 = _fold_level(idx, cur, c1, 2)
    cur, c2 = _fold_level(idx, cur, c2, 4)
    cur, c3 = _fold_level(idx, cur, c3, 8)
    cur, c4 = _fold_level(idx, cur, c4, 16)
    cur, c5 = _fold_level(idx, cur, c5, 32)
    cur, c6 = _fold_level(idx, cur, c6, 64)
    return c0, c1, c2, c3, c4, c5, c6, cur


@triton.jit
def _wide_acc(src_tile, kp, gp, cols, row_ok, col0, k, inv_norm):
    col_idx = cols + col0.to(tl.int64)
    in_k = col_idx < k
    key = tl.load(kp + col_idx, in_k, 0.0).to(tl.float32) * inv_norm
    dec = tl.exp(tl.load(gp + col_idx, in_k, 0.0))
    st = tl.load(src_tile + col0.to(tl.int64), row_ok & in_k[None, :], 0.0)
    return st * dec[None, :] * key[None, :]


@triton.jit
def _wide_k(src_p, dst_p, vp_r, kp, gp, bp, snap, cnt, rem, v, k, norm):
    """Stream 128-wide chunks in the same reduction order as the baseline."""
    BK: tl.constexpr = 128
    BV: tl.constexpr = 4
    rows = tl.arange(0, BV).to(tl.int64)
    cols = tl.arange(0, BK).to(tl.int64)
    row_ok = rows[:, None] < rem
    off = rows[:, None] * k + cols[None, :]
    src_tile, dst_tile = src_p + off, dst_p + off
    chunks = tl.full((), 2, tl.int32)
    for _ in tl.static_range(6):
        chunks = tl.where(chunks.to(tl.int64) * BK < k, chunks * 2, chunks)
    z1, z2 = tl.zeros((BK,), tl.float32), tl.zeros((BV, BK), tl.float32)
    for t in range(cnt):
        step = t.to(tl.int64)
        kt, gt = kp + step * k, gp + step * k
        val = tl.load(vp_r + step * v + rows, rows < rem, 0.0).to(tl.float32)
        beta, inv_norm = tl.load(bp + step), tl.full((), 1.0, tl.float32)
        if norm:
            n0, n1, n2, n3, n4, n5, n6, nsq = z1, z1, z1, z1, z1, z1, z1, z1
            for i in range(0, chunks):
                cj = cols + (_bitrev(i, chunks) * BK).to(tl.int64)
                xk = tl.load(kt + cj, cj < k, 0.0).to(tl.float32)
                n0, n1, n2, n3, n4, n5, n6, nsq = _carry_fold(
                    i, xk * xk, n0, n1, n2, n3, n4, n5, n6
                )
            inv_norm = tl.rsqrt(tl.sum(nsq, axis=0) + 1.0e-6)
        a0, a1, a2, a3, a4, a5, a6, acc = z2, z2, z2, z2, z2, z2, z2, z2
        for i in range(0, chunks):
            col0 = _bitrev(i, chunks) * BK
            av = _wide_acc(src_tile, kt, gt, cols, row_ok, col0, k, inv_norm)
            a0, a1, a2, a3, a4, a5, a6, acc = _carry_fold(
                i, av, a0, a1, a2, a3, a4, a5, a6
            )
        delta = (val - _proj_tree(acc, BV, BK)) * beta
        for j in range(0, k, BK):
            cj = cols + j.to(tl.int64)
            in_k = cj < k
            in_t = row_ok & in_k[None, :]
            xk = tl.load(kt + cj, in_k, 0.0).to(tl.float32) * inv_norm
            dk = tl.exp(tl.load(gt + cj, in_k, 0.0))
            upd = tl.load(src_tile + j.to(tl.int64), in_t, 0.0) * dk[None, :]
            upd = upd + delta[:, None] * xk[None, :]
            tl.store(src_tile + j.to(tl.int64), upd, in_t)
            if step == snap:
                tl.store(dst_tile + j.to(tl.int64), upd, in_t)


@_jit
def _commit_kda_replayssm_spec_all_layers_kernel_v0(
    state,
    values,
    keys,
    gates,
    betas,
    indices,
    accepts,
    tracks,
    steps,
    tasks,
    layers_hv,
    slots,
    hv,
    ratio,
    window,
    v,
    k,
    nid: tl.int64,
    norm: tl.int32,
    BK: tl.constexpr,
    BV: tl.constexpr,
    EX: tl.constexpr,
    i0,
    i1,
    i2,
    i3,
    sl,
    vl,
    kl,
    gl,
    bl,
    ss,
    vs,
    ks,
    gs,
    bs,
):
    R: tl.constexpr = 64 if BV > 64 else BV
    WIDE_K_ROWS: tl.constexpr = 4
    E: tl.constexpr = EX == 2
    tiles, sk = (v - 1) // BV + 1, (BK if E else k)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        grp = task // tiles
        tid, req_i = task - grp * tiles, grp // layers_hv
        req, lh = req_i.to(tl.int64), grp - req_i * layers_hv
        slot, acc = _load_idx(indices, req, i0), _load_idx(accepts, req, i1)
        valid = (slot >= 0) & (slot > nid) & (slot < slots) & (acc > 0)
        cnt = tl.minimum(acc, window).to(tl.int32)
        if valid:
            dst, snap = _track(
                tracks, steps, req, i2, i3, slot, slots, nid, cnt
            )
            ly_i = lh // hv
            hd_i = lh - ly_i * hv
            ly, hd = ly_i.to(tl.int64), hd_i.to(tl.int64)
            row0, st_l = tid.to(tl.int64) * BV, state + ly * sl
            v_step, k_step = hd * window, (hd_i // ratio).to(tl.int64) * window
            vp = values + ly * vl + slot * vs + v_step * v
            kp = keys + ly * kl + slot * ks + k_step * sk
            gp = gates + ly * gl + slot * gs + v_step * sk
            bp = betas + ly * bl + slot * bs + v_step
            base, rem = st_l + (hd * v + row0) * sk, v - row0
            st_p, tg_b, vr = base + slot * ss, base + dst * ss, vp + row0
            if BV == WIDE_K_ROWS:
                _wide_k(st_p, tg_b, vr, kp, gp, bp, snap, cnt, rem, v, k, norm)
            else:
                cols, rv0 = tl.arange(0, BK), tl.arange(0, R)
                rb = row0 + rv0
                t_off = tl.arange(0, R * BK) if E else rv0[:, None] * k + cols
                t_msk = None if E else (rb[:, None] < v) & (cols[None, :] < k)
                for ro in tl.static_range(0, BV, R):
                    rows, st_r = rb + ro, st_p + ro * sk
                    tg_r = tg_b + ro * sk if tracks is not None else None
                    tile = _load_tile(st_r, t_off, t_msk, R, BK, E)
                    for step_i in range(cnt):
                        step = step_i.to(tl.int64)
                        kt, gt = kp + step * sk + cols, gp + step * sk + cols
                        vt = vp + step * v + rows
                        if E:
                            rk, gv, rv = tl.load(kt), tl.load(gt), tl.load(vt)
                        else:
                            km = cols < k
                            rk, gv = tl.load(kt, km, 0.0), tl.load(gt, km, 0.0)
                            rv = tl.load(vt, rows < v, 0.0)
                        key, dec = rk.to(tl.float32), tl.exp(gv)
                        if norm:
                            key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1.0e-6)
                        tile = dec[None, :] * tile
                        err = rv.to(tl.float32) - _proj_tree(
                            key[None, :] * tile, R, BK
                        )
                        tile = (
                            tile
                            + key[None, :]
                            * (err * tl.load(bp + step))[:, None]
                        )
                        _save_snap(tg_r, tile, t_off, t_msk, step_i == snap, E)
                    _store_rows(st_r, tile, t_off, t_msk, E)


if _VERSION == "v1":
    import triton.experimental.tle.language as tle

    @triton.jit
    def _elem(buf, idx):
        return tle.dsa.extract_element(buf, (idx,))

    @triton.jit
    def _row(buf, row_idx, col0: tl.constexpr, width: tl.constexpr):
        sl = tle.dsa.extract_slice(buf, (row_idx, col0), (1, width), (1, 1))
        return sl.reshape(width)

    @triton.jit
    def _proj_sum(prod, r: tl.constexpr, w: tl.constexpr):
        """Add corresponding halves before reducing eight lanes at a time."""
        if w == 128:
            x = tle.dsa.extract_slice(prod, (0, 0), (r, 64), (1, 1))
            x = x + tle.dsa.extract_slice(prod, (0, 64), (r, 64), (1, 1))
            W2: tl.constexpr = 64
        else:
            x = prod
            W2: tl.constexpr = w
        p1 = tl.sum(x.reshape(r * W2 // 8, 8), axis=1)
        tle.dsa.ascend.compile_hint(p1, "disable_bubble_up")
        return tl.sum(p1.reshape(r, W2 // 8), axis=1) if W2 > 8 else p1

    @triton.jit
    def _load_2d(
        p, m, n, s, T: tl.constexpr, W: tl.constexpr, M: tl.constexpr
    ):
        if M > 0:
            bp = tl.make_block_ptr(p, (m, n), (s, 1), (0, 0), (T, W), (1, 0))
            bchk: tl.constexpr = (0, 1)
            out = tl.load(bp, boundary_check=bchk, padding_option="zero")
        else:
            r, c = tl.arange(0, T), tl.arange(0, W)
            msk = (r[:, None] < m) & (c[None, :] < n)
            out = tl.load(
                p + r[:, None].to(tl.int64) * s + c[None, :], msk, 0.0
            )
        return out

    @triton.jit
    def _val(
        p, n, r, v, fw, T: tl.constexpr, V: tl.constexpr, M: tl.constexpr
    ):
        """Load values using a mask, a block pointer or a full tile."""
        if M > 0:
            if v == V:
                vo = tl.arange(0, T * V)
                raw = (
                    tl.load(p + vo)
                    if (M == 2 and fw)
                    else tl.load(p + vo, vo < n * V, 0.0)
                )
                out = raw.to(tl.float32).reshape(T, V)
            else:
                if M == 2 and fw:
                    bp = tl.make_block_ptr(
                        p, (T, V), (v, 1), (0, 0), (T, V), (1, 0)
                    )
                    out = tl.load(bp).to(tl.float32)
                else:
                    out = _load_2d(p, n, r, v, T, V, 1).to(tl.float32)
        else:
            out = _load_2d(p, n, r, v, T, V, 0).to(tl.float32)
        return out

    @triton.jit
    def _kgb(
        kt, gt, bt, n, f, T: tl.constexpr, K: tl.constexpr, U: tl.constexpr
    ):
        kg, to = tl.arange(0, T * K), tl.arange(0, T)
        if U and f:
            kw, gw, bw = tl.load(kt + kg), tl.load(gt + kg), tl.load(bt + to)
        else:
            km = kg < n * K
            kw, gw = tl.load(kt + kg, km, 0.0), tl.load(gt + kg, km, 0.0)
            bw = tl.load(bt + to, to < n, 0.0)
        return kw, gw, bw

    @triton.jit
    def _norm_k(kr, norm, scale: tl.constexpr):
        if norm:
            nsq = tl.sum(kr * kr, axis=1) + 1.0e-6
            out = kr * (tl.rsqrt(nsq) * scale)[:, None]
        else:
            out = kr if scale == 1.0 else (kr * scale)
        return out

    @triton.jit
    def _prep(k, v, b, nm, T: tl.constexpr, V: tl.constexpr, K: tl.constexpr):
        """Scale projections by 1/32 to limit overflow during reduction."""
        R: tl.constexpr = 64 if V > 64 else V
        REMAT_K: tl.constexpr = k.dtype == tl.float32 and K == 128
        kr = k.to(tl.float32).reshape(T, K)
        if REMAT_K:
            key_s = _norm_k(kr, nm, 0.03125)
            key_n = key_s
        else:
            key_n = _norm_k(kr, nm, 1.0)
            key_s = key_n * 0.03125
        val_s = (v * 0.03125) if V <= R else v
        beta_s = b * (32.0 if V <= R else 1.0)
        if K >= 64:
            if V <= R:
                tle.dsa.ascend.compile_hint(val_s, "disable_bubble_up")
            tle.dsa.ascend.compile_hint(beta_s, "disable_bubble_up")
        return key_n, key_s, val_s, beta_s

    @_jit
    def _commit_kda_replayssm_spec_all_layers_kernel_v1(
        state,
        values,
        keys,
        gates,
        betas,
        indices,
        accepts,
        tracks,
        steps,
        tasks,
        layers_hv,
        slots,
        hv,
        ratio,
        window,
        v,
        k,
        nid: tl.int64,
        norm: tl.int32,
        BK: tl.constexpr,
        BV: tl.constexpr,
        EX: tl.constexpr,
        i0=None,
        i1=None,
        i2=None,
        i3=None,
        sl=None,
        vl=None,
        kl=None,
        gl=None,
        bl=None,
        ss=None,
        vs=None,
        ks=None,
        gs=None,
        bs=None,
    ):
        R: tl.constexpr = 64 if BV > 64 else BV
        WIDE_K_ROWS: tl.constexpr = 4
        E: tl.constexpr = EX == 2
        K_EX: tl.constexpr = EX > 0
        UF: tl.constexpr = E and (BK >= 64)
        VM: tl.constexpr = 2 if UF else (1 if (E or BK > 32) else 0)
        LM: tl.constexpr = 1 if BK > 32 else 0
        BT: tl.constexpr = 2 if BK <= 32 else 8
        tiles, sk = (v - 1) // BV + 1, (BK if K_EX else k)
        hv64, kh64 = hv.to(tl.int64), (hv // ratio).to(tl.int64)
        s_st0, st_ly0 = hv64 * v * sk, slots * hv64 * v * sk
        v_ls0, k_ls0 = hv64 * window * v, kh64 * window * sk
        g_ls0, b_ls0 = hv64 * window * sk, hv64 * window
        for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
            grp = task // tiles
            tid, req_i = task - grp * tiles, grp // layers_hv
            req, lh = req_i.to(tl.int64), grp - req_i * layers_hv
            slot, acc = _load_idx(indices, req, i0), _load_idx(
                accepts, req, i1
            )
            valid = (slot >= 0) & (slot > nid) & (slot < slots) & (acc > 0)
            cnt = tl.minimum(acc, window).to(tl.int32)
            if valid:
                dst, snap = _track(
                    tracks, steps, req, i2, i3, slot, slots, nid, cnt
                )
                ly_i = lh // hv
                hd_i = lh - ly_i * hv
                ly, hd = ly_i.to(tl.int64), hd_i.to(tl.int64)
                row0 = tid.to(tl.int64) * BV
                if sl is None:
                    ls = ly * slots + slot
                    s_st, st_l = s_st0, state + ly * st_ly0
                    v_ls, k_ls = values + ls * v_ls0, keys + ls * k_ls0
                    g_ls, b_ls = gates + ls * g_ls0, betas + ls * b_ls0
                else:
                    st_l, s_st = state + ly * sl, ss
                    v_ls = values + ly * vl + slot * vs
                    k_ls = keys + ly * kl + slot * ks
                    g_ls = gates + ly * gl + slot * gs
                    b_ls = betas + ly * bl + slot * bs
                v_step, k_step = (
                    hd * window,
                    (hd_i // ratio).to(tl.int64) * window,
                )
                vp, kp = v_ls + v_step * v, k_ls + k_step * sk
                gp, bp = g_ls + v_step * sk, b_ls + v_step
                base, rem = st_l + (hd * v + row0) * sk, v - row0
                st_p, tg_b, vr = (
                    base + slot * s_st,
                    base + dst * s_st,
                    vp + row0,
                )
                if BV == WIDE_K_ROWS:
                    _wide_k(
                        st_p, tg_b, vr, kp, gp, bp, snap, cnt, rem, v, k, norm
                    )
                else:
                    r_vec, cols = tl.arange(0, R), tl.arange(0, BK)
                    r_base = row0 + r_vec
                    s_off = (
                        tl.arange(0, R * BK)
                        if K_EX
                        else r_vec[:, None] * k + cols
                    )
                    r_msk = (r_base[:, None] < v) & (cols[None, :] < k)
                    s_msk = (
                        None if E else ((s_off < rem * BK) if K_EX else r_msk)
                    )
                    t_offs = tl.arange(0, BT)
                    for start in range(0, cnt, BT):
                        live = tl.minimum(cnt - start, BT)
                        full = start + BT <= window
                        t0, s_rel = start.to(tl.int64), snap - start
                        vc, bt = vr + t0 * v, bp + t0
                        kt, gt = kp + t0 * sk, gp + t0 * sk
                        if K_EX:
                            kw, gw, bw = _kgb(
                                kt, gt, bt, live, full, BT, BK, UF
                            )
                            vw = _val(vc, live, rem, v, full, BT, BV, VM)
                        else:
                            kw = _load_2d(kt, live, k, k, BT, BK, LM)
                            gw = _load_2d(gt, live, k, k, BT, BK, LM)
                            vw = _val(vc, live, rem, v, False, BT, BV, LM)
                            bw = tl.load(bt + t_offs, t_offs < live, 0.0)
                        st_lo = _load_tile(st_p, s_off, s_msk, R, BK, E)
                        st_hi = (
                            _load_tile(st_p + R * sk, s_off, None, R, BK, E)
                            if BV > R
                            else None
                        )
                        decay = tl.exp(gw.reshape(BT, BK))
                        REMAT_K: tl.constexpr = (
                            kw.dtype == tl.float32 and BK == 128
                        )
                        key_n, key_s, val_s, beta_s = _prep(
                            kw, vw, bw, norm, BT, BV, BK
                        )
                        for ro in tl.static_range(0, BV, R):
                            tile = st_lo if ro == 0 else st_hi
                            tg_r = (
                                tg_b + ro * sk if tracks is not None else None
                            )
                            for j in range(0, live):
                                kj, dj = _row(key_s, j, 0, BK), _row(
                                    decay, j, 0, BK
                                )
                                vj, bj = _row(val_s, j, ro, R), _elem(
                                    beta_s, j
                                )
                                kf = (
                                    kj * 32.0
                                    if REMAT_K
                                    else _row(key_n, j, 0, BK)
                                )
                                tile = dj[None, :] * tile
                                p = _proj_sum(kj[None, :] * tile, R, BK)
                                err = (
                                    (vj - p)
                                    if BV <= R
                                    else tl.fma(p, -32.0, vj)
                                )
                                tile = tl.fma(
                                    kf[None, :], (err * bj)[:, None], tile
                                )
                                _save_snap(
                                    tg_r, tile, s_off, s_msk, j == s_rel, E
                                )
                            _store_rows(st_p + ro * sk, tile, s_off, s_msk, E)

    _kernel = _commit_kda_replayssm_spec_all_layers_kernel_v1
else:
    _kernel = _commit_kda_replayssm_spec_all_layers_kernel_v0


@lru_cache(maxsize=None)
def _vector_core_count(dev_idx: int) -> int:
    try:
        u = triton.runtime.driver.active.utils
        cores = int(u.get_device_properties(dev_idx).get("num_vectorcore", 0))
    except (AttributeError, RuntimeError):
        return _DEFAULT_VECTOR_CORES
    return cores if cores > 0 else _DEFAULT_VECTOR_CORES


def _inner_contiguous(t: torch.Tensor) -> bool:
    s, st, exp = t.shape, t.stride(), 1
    for dim in range(t.ndim - 1, 1, -1):
        if s[dim] > 1 and st[dim] != exp:
            return False
        exp *= s[dim]
    return True


def _outer_desc(t: torch.Tensor, is_state: bool):
    """Return layer and slot strides and the inner tile size in bytes."""
    el = t.element_size()
    if t.is_contiguous():
        return t.data_ptr(), t.numel() * el, []
    outer_n = 1 if t.ndim == 1 else 2
    span = math.prod(t.shape[outer_n:]) * el
    dims = []
    for n, s in zip(t.shape[:outer_n], t.stride()[:outer_n]):
        if n <= 1:
            continue
        if is_state and s <= 0:
            raise ValueError("KDA checkpoint must not broadcast write tiles")
        if s < 0:
            raise ValueError("KDA inputs must not have negative strides")
        if s > 0:
            dims.append((n, s * el))
    dims.sort()
    return t.data_ptr(), span, dims


def _self_disjoint(span: int, dims: list[tuple[int, int]]) -> bool:
    """Check that state tiles for distinct layers and slots do not overlap."""
    if not dims:
        return True
    if any(s < span for _, s in dims):
        return False
    if len(dims) == 1:
        return True
    (na, sa), (nb, sb) = dims
    (s_lo, n_lo), (s_hi, _) = sorted(((sa, na), (sb, nb)))
    if s_hi >= (n_lo - 1) * s_lo + span:
        return True
    for di in range(1, na):
        dj0 = max(-(nb - 1), min(nb - 1, (-di * sa) // sb))
        dj1 = min(nb - 1, dj0 + 1)
        if abs(di * sa + dj0 * sb) < span or abs(di * sa + dj1 * sb) < span:
            return False
    return True


def _ap_disjoint(b0, p0, n0, s0, b1, p1, n1, s1) -> bool:
    """Return True for disjoint sequences of strided byte intervals."""
    if b0 + (n0 - 1) * p0 + s0 <= b1 or b1 + (n1 - 1) * p1 + s1 <= b0:
        return True
    if n0 > n1:
        b0, p0, n0, s0, b1, p1, n1, s1 = b1, p1, n1, s1, b0, p0, n0, s0
    # Use the stride GCD to rule out overlap before scanning intervals.
    if p0 and p1:
        g = math.gcd(p0, p1)
        rem = (b1 - b0) % g
        if rem >= s0 and g - rem >= s1:
            return True
    if not p1:
        return False if n0 == 1 else _ap_disjoint(b1, 0, 1, s1, b0, p0, n0, s0)
    for i in range(n0):
        pos = b0 + i * p0
        lo = max(0, (pos - b1 - s1) // p1 + 1)
        hi = min(n1 - 1, (pos + s0 - 1 - b1) // p1)
        if lo <= hi:
            return False
    return True


def _validate_writes(state: torch.Tensor, readers: tuple) -> None:
    """Reject overlapping checkpoint writes while allowing disjoint gaps."""
    b0, s0, dims0 = _outer_desc(state, True)
    if not _self_disjoint(s0, dims0):
        raise ValueError("KDA checkpoint requires disjoint write tiles")
    end0 = b0 + sum((n - 1) * s for n, s in dims0) + s0
    out_n0, out_s0 = dims0[0] if len(dims0) == 2 else (1, 0)
    n0, p0 = dims0[-1] if dims0 else (1, 0)
    for x in readers:
        if not x.numel():
            continue
        b1, s1, dims1 = _outer_desc(x, False)
        end1 = b1 + sum((n - 1) * s for n, s in dims1) + s1
        if end0 <= b1 or end1 <= b0:
            continue
        out_n1, out_s1 = dims1[0] if len(dims1) == 2 else (1, 0)
        n1, p1 = dims1[-1] if dims1 else (1, 0)
        for i0 in range(out_n0):
            r0 = b0 + i0 * out_s0
            for i1 in range(out_n1):
                if not _ap_disjoint(
                    r0, p0, n0, s0, b1 + i1 * out_s1, p1, n1, s1
                ):
                    raise ValueError("KDA checkpoint must not overlap inputs")


def _select_tile(v: int, k: int, groups: int, cores: int):
    """Select tile sizes, the mask mode and the task count."""
    # EX is 2 for full tiles, 1 for full K only and 0 for masked tiles.
    if k > _MAX_FAST_KEY:
        wide_t = groups * ((v - 1) // _WIDE_K_ROWS + 1)
        return _MAX_FAST_KEY, _WIDE_K_ROWS, 0, wide_t
    bk = 8 if k <= 8 else (32 if k <= 32 else (64 if k <= 64 else 128))
    k_ex = k == bk
    bv = 8 if bk < 32 else (64 if bk >= 64 and k_ex and v % 64 == 0 else 32)
    if bk == 32 and k_ex and v % 8 == 0 and groups * (v // 8) <= cores // 2:
        bv = 8
    tasks = groups * ((v - 1) // bv + 1)
    # On 910B3, paired tiles reuse loads but cost about 5/3 per wave.
    if bk == _MAX_FAST_KEY and k_ex and v % 128 == 0:
        pair_t = groups * (v // 128)
        single_w = (tasks + cores - 1) // cores
        paired_w = (pair_t + cores - 1) // cores
        if 5 * paired_w < 3 * single_w:
            bv, tasks = 128, pair_t
    ex = 2 if (k_ex and v % bv == 0) else (1 if (k_ex and bk >= 32) else 0)
    return bk, bv, ex, tasks


def commit_kda_replayssm_spec_all_layers(
    *,
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    g_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
) -> None:
    """Replay accepted prefixes in place for K <= 16384 and |beta| <= 1e37."""
    st = checkpoint_state
    caches = (rawv_cache, rawk_cache, g_cache, beta_cache)
    if st.ndim != 5 or tuple(x.ndim for x in caches) != (5, 5, 5, 4):
        raise ValueError("KDA ReplaySSM expects 5D state and window views")
    L, S, hv, v, k = st.shape
    kh, win = rawk_cache.shape[2], rawv_cache.shape[-2]
    shp = (L, S, hv, win)
    bad_dt = any(x.dtype != torch.float32 for x in (st, g_cache, beta_cache))
    if bad_dt or any(x.dtype not in _RAW_DTYPES for x in caches[:2]):
        raise ValueError("KDA ReplaySSM received invalid tensor dtypes")
    exp = ((*shp, v), (L, S, kh, win, k), (*shp, k), shp)
    if not kh or hv % kh or tuple(x.shape for x in caches) != exp:
        raise ValueError("KDA ReplaySSM received incompatible window shapes")
    has_trk = mamba_track_indices is not None
    if has_trk != (mamba_steps_to_track is not None):
        raise ValueError("KDA ReplaySSM tracking inputs must be paired")
    B = ssm_state_indices.numel()
    meta = (ssm_state_indices, accept_lens)
    if has_trk:
        meta += (mamba_track_indices, mamba_steps_to_track)
    dev = st.device
    bad_m = any(t.shape != (B,) or t.dtype not in _META_DTYPES for t in meta)
    bad_d = dev.type != "npu" or any(t.device != dev for t in caches + meta)
    if bad_m or bad_d:
        raise ValueError("KDA ReplaySSM invalid metadata or device")
    if not (B and L and S and hv and v and k and win):
        return

    ins = (st, *caches)
    all_c = all(x.is_contiguous() for x in ins)
    if not all_c and not all(_inner_contiguous(x) for x in ins):
        raise ValueError("KDA ReplaySSM requires contiguous inner dimensions")
    _validate_writes(st, caches + meta)

    idx = dev.index if dev.index is not None else torch.npu.current_device()
    cores = _vector_core_count(idx)
    bk, bv, ex, tasks = _select_tile(v, k, L * hv * B, cores)
    workers = min(tasks, cores)
    if k > _MAX_WIDE_KEY or win > _MAX_I32 or tasks > _MAX_I32 - workers:
        raise ValueError("KDA ReplaySSM exceeds supported K or int32 limit")

    meta4 = meta if has_trk else (*meta, None, None)
    dims = (tasks, L * hv, S, hv, hv // kh)
    dims += (win, v, k, null_block_id, int(use_qk_l2norm_in_kernel))
    meta_c = all(x.is_contiguous() for x in meta)
    ms = tuple(x.stride(0) for x in meta) + (() if has_trk else (0, 0))
    if _VERSION == "v1" and all_c:
        strides, ex_arg = (() if meta_c else ms), ex
    else:
        strides = ms + tuple(x.stride(i) for i in (0, 1) for x in ins)
        ex_arg = ex if _VERSION == "v1" else (2 if ex == 2 else 0)
    _kernel[(workers,)](*ins, *meta4, *dims, bk, bv, ex_arg, *strides, **_OPTS)


__all__ = ["commit_kda_replayssm_spec_all_layers"]

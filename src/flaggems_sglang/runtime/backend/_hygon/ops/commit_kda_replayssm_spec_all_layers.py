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

"""Hygon KDA replay with Triton v0 and TLE v1."""

import math
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )

_MAX_GRID, _INT32_MAX = 65535, (1 << 31) - 1
_LOG2E = tl.constexpr(1.4426950408889634)
_RAW_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_INDEX_DTYPES = (torch.int32, torch.int64)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _inner_contiguous(tensor: torch.Tensor) -> bool:
    """Return True when inner dimensions [2:] are contiguous."""
    step = 1
    for sz, st in zip(
        reversed(tensor.shape[2:]), reversed(tensor.stride()[2:])
    ):
        if sz > 1 and st != step:
            return False
        step *= sz
    return True


def _outer_desc(t: torch.Tensor, is_state: bool):
    el = t.element_size()
    if t.is_contiguous():
        return t.data_ptr(), t.numel() * el, []
    out_n = 1 if t.ndim == 1 else 2
    span, dims = math.prod(t.shape[out_n:]) * el, []
    for n, s in zip(t.shape[:out_n], t.stride()[:out_n]):
        if n > 1:
            _require(not (is_state and s <= 0) and s >= 0, "Invalid stride")
            if s > 0:
                dims.append((n, s * el))
    dims.sort()
    return t.data_ptr(), span, dims


def _ap_disjoint(b0, p0, n0, s0, b1, p1, n1, s1) -> bool:
    if b0 + (n0 - 1) * p0 + s0 <= b1 or b1 + (n1 - 1) * p1 + s1 <= b0:
        return True
    if n0 > n1:
        b0, p0, n0, s0, b1, p1, n1, s1 = b1, p1, n1, s1, b0, p0, n0, s0
    if p0 and p1:
        g = math.gcd(p0, p1)
        if s0 <= (b1 - b0) % g <= g - s1:
            return True
    if not p1:
        return False if n0 == 1 else _ap_disjoint(b1, 0, 1, s1, b0, p0, n0, s0)
    for i in range(n0):
        x = b0 + i * p0
        lo = max(0, (x - b1 - s1) // p1 + 1)
        if lo <= min(n1 - 1, (x + s0 - 1 - b1) // p1):
            return False
    return True


def _validate_writes(state: torch.Tensor, readers: tuple) -> None:
    """Reject overlapping checkpoint writes while allowing disjoint gaps."""
    b0, s0, d0 = _outer_desc(state, True)
    _require(all(s >= s0 for _, s in d0), "KDA state requires disjoint tiles")
    if len(d0) == 2:
        (na, sa), (nb, sb) = d0
        (slo, nlo), (shi, _) = sorted(((sa, na), (sb, nb)))
        if shi < (nlo - 1) * slo + s0:
            for di in range(1, na):
                dj = max(-(nb - 1), min(nb - 1, (-di * sa) // sb))
                d1, d2 = di * sa + dj * sb, di * sa + min(nb - 1, dj + 1) * sb
                _require(abs(d1) >= s0 and abs(d2) >= s0, "KDA state overlap")
    end0 = b0 + sum((n - 1) * s for n, s in d0) + s0
    on0, os0 = d0[0] if len(d0) == 2 else (1, 0)
    n0, p0 = d0[-1] if d0 else (1, 0)
    for x in readers:
        if not x.numel():
            continue
        xs = x.untyped_storage()
        if end0 <= xs.data_ptr() or xs.data_ptr() + xs.nbytes() <= b0:
            continue
        b1, s1, d1 = _outer_desc(x, False)
        if end0 <= b1 or b1 + sum((n - 1) * s for n, s in d1) + s1 <= b0:
            continue
        on1, os1 = d1[0] if len(d1) == 2 else (1, 0)
        n1, p1 = d1[-1] if d1 else (1, 0)
        for i0 in range(on0):
            for i1 in range(on1):
                r0, r1 = b0 + i0 * os0, b1 + i1 * os1
                ok = _ap_disjoint(r0, p0, n0, s0, r1, p1, n1, s1)
                _require(ok, "KDA checkpoint must not overlap input caches")


def _rebase(t: torch.Tensor):
    off = t.storage_offset()
    if not off:
        return t, 0
    base = torch.empty(0, dtype=t.dtype, device=t.device)
    bp = base.set_(t.untyped_storage()).data_ptr()
    ok = not (bp & 15) and bp + off * t.element_size() == t.data_ptr()
    return (base, off) if ok else (t, 0)


@triton.jit
def _aligned(val, VEC: tl.constexpr):
    return tl.max_contiguous(tl.multiple_of(val, VEC), VEC)


@triton.jit
def _decode_request(meta_ptrs, meta_strides, div_cfg, lim_cfg, pids):
    indices, accept, trk_idx, trk_step = meta_ptrs
    s_idx, s_acc, s_trk, s_trks = meta_strides
    tiles, hpk = div_cfg
    win, min_s, max_s, has_trk = lim_cfg
    block, req, layer = pids
    slot = tl.load(indices + req * s_idx).to(tl.int64)
    steps = tl.minimum(tl.load(accept + req * s_acc).to(tl.int64), win)
    trk_s = tl.full((), -1, tl.int64)
    trk_t = trk_s
    if has_trk != 0:
        trk_s = tl.load(trk_idx + req * s_trk).to(tl.int64)
        trk_t = tl.load(trk_step + req * s_trks).to(tl.int64)
    valid = (slot >= min_s) & (slot < max_s) & (steps > 0)
    trk_ok = (trk_s >= min_s) & (trk_s < max_s) & (trk_s != slot)
    snap = (has_trk != 0) & trk_ok & (trk_t >= 0) & (trk_t < steps)
    dst_s, trk_at = tl.where(snap, trk_s, slot), tl.where(snap, trk_t, -1)
    split32 = tl.where(snap, trk_at + 1, steps).to(tl.int32)
    head = block if tiles == 1 else block // tiles
    tile_idx = (block - head * tiles).to(tl.int64)
    kh = (head if hpk == 1 else head // hpk.to(tl.uint32)).to(tl.int64)
    pos = (layer, slot, dst_s, head.to(tl.int64), kh, tile_idx)
    return valid, pos, split32, steps.to(tl.int32), snap, trk_at


@triton.jit
def _bounded_fold(
    h, start, stop, ptrs, masks, kv_dims, norm, VEC: tl.constexpr
):
    pk, pv, pg, pb = ptrs
    keep_k, keep_v = masks
    k, v = kv_dims
    BV: tl.constexpr = h.shape[0]
    BK: tl.constexpr = h.shape[1]
    C: tl.constexpr = pk.shape[0] // BK
    state = tl.reshape(h, (BV // C, C, BK))
    for t in range(start, stop):
        t64 = t.to(tl.int64)
        tk, tv = tl.multiple_of(t64 * k, VEC), tl.multiple_of(t64 * v, VEC)
        vr = tl.load(_aligned(pv + tv, VEC), keep_v, 0).to(tl.float32)
        val, beta_s = tl.reshape(vr, (BV // C, C)), tl.load(pb + t64)
        rg = tl.reshape(tl.load(_aligned(pg + tk, VEC), keep_k, 0), (C, BK))
        kr = tl.load(_aligned(pk + tk, VEC), keep_k, 0).to(tl.float32)
        key = tl.reshape(kr, (C, BK))
        inv = tl.rsqrt(tl.sum(key * key, 1) + 1e-6)[:, None]
        key = tl.where(norm, key * inv, key)
        gated = state * tl.math.exp2(rg * _LOG2E)[None, :, :]
        dot = tl.sum(gated * key[None, :, :], 2)
        state = gated + ((val - dot) * beta_s)[:, :, None] * key[None, :, :]
    return tl.reshape(state, (BV, BK))


@triton.jit
def _resident_block(
    mem,
    strides,
    pos,
    cfg,
    FULL: tl.constexpr,
    BK: tl.constexpr,
    VEC: tl.constexpr,
):
    caches, offs = mem
    h0, rawv, rawk, gate, beta = caches
    oh, ov, ok_o, og = offs
    pitch_s, slot_s = strides
    lp, blp = pitch_s
    ss, vs, ks, gs, bs = slot_s
    lay, src_s, dst_s, head, key_head, tile_idx = pos
    w64, k_arg, v_arg, sp, st, snap, norm = cfg
    k = tl.multiple_of(k_arg.to(tl.int64) * VEC, VEC)
    v = tl.multiple_of(v_arg.to(tl.int64) * VEC, VEC)
    src_off, b_off = lay * lp + src_s, lay * blp + src_s
    dst = h0 + tl.multiple_of(oh + src_off * ss + head * v * k, VEC)
    trk_d = tl.multiple_of((dst_s - src_s) * ss, VEC)
    rk_o = ok_o + src_off * ks + key_head * w64 * k
    rv_o = ov + src_off * vs + head * w64 * v
    rg_o = og + src_off * gs + head * w64 * k
    pk, pv = rawk + tl.multiple_of(rk_o, VEC), rawv + tl.multiple_of(rv_o, VEC)
    pg = gate + tl.multiple_of(rg_o, VEC)
    pb = beta + b_off * bs + head * w64
    BV: tl.constexpr = 16 if FULL else (8 if BK == 8 else BK // 16)
    C: tl.constexpr = 1 if BK == 8 else 4
    first = tile_idx * BV
    bd, bv_p = (dst + first * BK, pv + first) if FULL else (dst, pv)
    ke, r0 = (BK if FULL else k), (0 if FULL else first)
    ok = _aligned(tl.arange(0, C * BK) % BK, VEC)
    ov_r, flat = r0 + tl.arange(0, BV), tl.arange(0, BV * BK)
    row, col = r0 + flat // BK, flat % BK
    off = _aligned(flat if FULL else row * ke + col, VEC)
    kk = tl.max_constancy(ok < ke, VEC)
    mh = tl.max_constancy((col < ke) & (row < v), VEC)
    keep = tl.full((BV * BK,), True, tl.int1) if FULL else mh
    mv = tl.max_constancy(ov_r < v, VEC)
    kv_m = tl.full((BV,), True, tl.int1) if FULL else mv
    ptrs, masks = (pk + ok, bv_p + ov_r, pg + ok, pb), (kk, kv_m)
    h = tl.reshape(tl.load(bd + off, keep, 0, cache_modifier=".cg"), (BV, BK))
    h = _bounded_fold(h, 0, sp, ptrs, masks, (ke, v), norm, VEC)
    if snap:
        h_f = tl.reshape(h, (BV * BK,))
        tl.store(bd + trk_d + off, h_f, keep, cache_modifier=".cs")
        h = _bounded_fold(h, sp, st, ptrs, masks, (ke, v), norm, VEC)
    tl.store(bd + off, tl.reshape(h, (BV * BK,)), keep, cache_modifier=".cs")


@triton.jit
def _wide_block(mem, strides, pos, cfg):
    BV: tl.constexpr = 8
    caches, offs = mem
    h0, rawv, rawk, gate, beta = caches
    oh, ov, ok_o, og = offs
    lay_s, slot_s = strides
    sl, vl, kl, gl, bl = lay_s
    ss, vs, ks, gs, bs = slot_s
    lay, src_s, dst_s, head, key_head, tile_idx = pos
    w64, k_arg, v_arg, steps, trk_at, norm = cfg
    kd, vd = k_arg.to(tl.int64), v_arg.to(tl.int64)
    rows = tile_idx * BV + tl.arange(0, BV).to(tl.int64)
    row_m, h_head = rows < vd, head * vd * kd
    h_base = h0 + oh + lay * sl + h_head + rows[:, None] * kd
    src_p, trk_p = h_base + src_s * ss, h_base + dst_s * ss
    pv = rawv + ov + lay * vl + src_s * vs + head * w64 * vd
    pk = rawk + ok_o + lay * kl + src_s * ks + key_head * w64 * kd
    pg = gate + og + lay * gl + src_s * gs + head * w64 * kd
    pb = beta + lay * bl + src_s * bs + head * w64
    lane = tl.arange(0, 256).to(tl.int64)
    for t in range(0, steps):
        t64 = t.to(tl.int64)
        k_t, g_t = pk + t64 * kd, pg + t64 * kd
        vf = tl.load(pv + t64 * vd + rows, row_m, 0.0).to(tl.float32)
        beta_s, sq = tl.load(pb + t64), 0.0
        for off in range(0, kd, 256):
            col, mk = off + lane, (norm != 0) & ((off + lane) < kd)
            kv = tl.load(k_t + col, mk, 0.0).to(tl.float32)
            sq += tl.sum(kv * kv, 0)
        scale = tl.where(norm != 0, tl.rsqrt(sq + 1e-6), 1.0)
        dot = tl.zeros((BV,), dtype=tl.float32)
        for off in range(0, kd, 256):
            col, mk = off + lane, (off + lane) < kd
            hm = row_m[:, None] & mk[None, :]
            kv = tl.load(k_t + col, mk, 0.0).to(tl.float32) * scale
            dec = tl.math.exp2(tl.load(g_t + col, mk, 0.0) * _LOG2E)
            hd = tl.load(src_p + col[None, :], hm, 0.0) * dec[None, :]
            dot += tl.sum(hd * kv[None, :], 1)
        delta = ((vf - dot) * beta_s)[:, None]
        for off in range(0, kd, 256):
            col, mk = off + lane, (off + lane) < kd
            hm = row_m[:, None] & mk[None, :]
            kv = tl.load(k_t + col, mk, 0.0).to(tl.float32) * scale
            dec = tl.math.exp2(tl.load(g_t + col, mk, 0.0) * _LOG2E)
            nh = tl.load(src_p + col[None, :], hm, 0.0) * dec[None, :]
            tl.store(src_p + col[None, :], nh + delta * kv[None, :], hm)
            if t == trk_at:
                tl.store(trk_p + col[None, :], nh + delta * kv[None, :], hm)


# Keep the storage base aligned and pass view offsets at runtime.
_BASE_NO_SPEC = (
    "beta indices accept trk_idx trk_step "
    "sl vl kl gl bl ss vs ks gs bs s_idx s_acc s_trk s_trks "
    "window min_slot num_slots tiles hpk k_arg v_arg norm has_trk"
).split()
_V0_NO_SPEC = ("oh", "ov", "ok_o", "og", *_BASE_NO_SPEC)
_V1_NO_SPEC = ("h0", "rawv", "rawk", "gate", *_BASE_NO_SPEC)


if _VERSION == "v0":

    @triton.jit(
        do_not_specialize=_V0_NO_SPEC,
        do_not_specialize_on_alignment=_V0_NO_SPEC,
    )
    def _commit_kda_replayssm_spec_all_layers_kernel_v0(
        h0,
        rawv,
        rawk,
        gate,
        beta,
        indices,
        accept,
        trk_idx,
        trk_step,
        oh: tl.int64,
        ov: tl.int64,
        ok_o: tl.int64,
        og: tl.int64,
        sl: tl.int64,
        vl: tl.int64,
        kl: tl.int64,
        gl: tl.int64,
        bl: tl.int64,
        ss: tl.int64,
        vs: tl.int64,
        ks: tl.int64,
        gs: tl.int64,
        bs: tl.int64,
        s_idx: tl.int64,
        s_acc: tl.int64,
        s_trk: tl.int64,
        s_trks: tl.int64,
        window: tl.int64,
        min_slot: tl.int64,
        num_slots: tl.int64,
        tiles: tl.uint32,
        hpk: tl.int32,
        k_arg: tl.int32,
        v_arg: tl.int32,
        norm: tl.int32,
        has_trk: tl.int32,
        PATH: tl.constexpr,
        BK: tl.constexpr,
        OPT: tl.constexpr,
    ):
        """Use full, masked or wide-K tiles for paths 0, 1 and 2."""
        blk = tl.program_id(0).to(tl.uint32)
        req, lay = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
        mem = ((h0, rawv, rawk, gate, beta), (oh, ov, ok_o, og))
        slot_s = (ss, vs, ks, gs, bs)
        m_p = (indices, accept, trk_idx, trk_step)
        m_s = (s_idx, s_acc, s_trk, s_trks)
        lims = (window, min_slot, num_slots, has_trk)
        ok, pos, sp, st, sn, trk_at = _decode_request(
            m_p, m_s, (tiles, hpk), lims, (blk, req, lay)
        )
        if not ok:
            return
        if PATH == 2:
            cfg = (window, k_arg, v_arg, st, trk_at, norm)
            _wide_block(mem, ((sl, vl, kl, gl, bl), slot_s), pos, cfg)
        else:
            p_st = ((sl, vl), slot_s)
            cfg = (window, k_arg, v_arg, sp, st, sn, norm != 0)
            _resident_block(mem, p_st, pos, cfg, PATH == 0, BK, OPT)

    _kernel = _commit_kda_replayssm_spec_all_layers_kernel_v0

else:
    from triton.experimental.tle.language import raw as tle_raw
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="hcu",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="KdaLdsTileHelper",
    )
    def _kda_lds_helper(*args, **kwargs): ...

    @triton.jit(
        do_not_specialize=_V1_NO_SPEC,
        do_not_specialize_on_alignment=_V1_NO_SPEC,
    )
    def _commit_kda_replayssm_spec_all_layers_kernel_v1(
        h0,
        rawv,
        rawk,
        gate,
        beta,
        indices,
        accept,
        trk_idx,
        trk_step,
        sl: tl.int64,
        vl: tl.int64,
        kl: tl.int64,
        gl: tl.int64,
        bl: tl.int64,
        ss: tl.int64,
        vs: tl.int64,
        ks: tl.int64,
        gs: tl.int64,
        bs: tl.int64,
        s_idx: tl.int64,
        s_acc: tl.int64,
        s_trk: tl.int64,
        s_trks: tl.int64,
        window: tl.int64,
        min_slot: tl.int64,
        num_slots: tl.int64,
        tiles: tl.uint32,
        hpk: tl.int32,
        k_arg: tl.int32,
        v_arg: tl.int32,
        norm: tl.int32,
        has_trk: tl.int32,
        PATH: tl.constexpr,
        BK: tl.constexpr,
        OPT: tl.constexpr,
    ):
        """Use HIP for path 0 and Triton for masked and wide-K tiles."""
        blk = tl.program_id(0).to(tl.uint32)
        lay, req = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
        mem = ((h0, rawv, rawk, gate, beta), (0, 0, 0, 0))
        slot_s = (ss, vs, ks, gs, bs)
        m_p = (indices, accept, trk_idx, trk_step)
        m_s = (s_idx, s_acc, s_trk, s_trks)
        lims = (window, min_slot, num_slots, has_trk)
        ok, pos, sp, st, sn, trk_at = _decode_request(
            m_p, m_s, (tiles, hpk), lims, (blk, req, lay)
        )
        if not ok:
            return
        if PATH == 2:
            cfg = (window, k_arg, v_arg, st, trk_at, norm)
            _wide_block(mem, ((sl, vl, kl, gl, bl), slot_s), pos, cfg)
        elif PATH == 0:
            lay_i, src_s, dst_s, head, key_head, tile_idx = pos
            TROWS: tl.constexpr = 32 if OPT >= 3 else (16 if OPT >= 1 else 8)
            row = tile_idx * TROWS
            u8 = tl.pointer_type(tl.uint8)
            vt: tl.constexpr = rawv.dtype.element_ty
            kt: tl.constexpr = rawk.dtype.element_ty
            v_half: tl.constexpr = 1 if vt == tl.bfloat16 else 2
            k_half: tl.constexpr = 1 if kt == tl.bfloat16 else 2
            v_code: tl.constexpr = 0 if vt == tl.float32 else v_half
            k_code: tl.constexpr = 0 if kt == tl.float32 else k_half
            dt_pair: tl.constexpr = v_code * 3 + k_code
            k64, v64 = k_arg.to(tl.int64), v_arg.to(tl.int64)
            src_o, trk_o = lay_i * sl + src_s, lay_i * sl + dst_s
            b_o, h_l = lay_i * vl + src_s, h0 + (head * v64 + row) * k64
            pv = rawv + src_o * vs + head * window * v64 + row
            pk = rawk + src_o * ks + key_head * window * k64
            pg = gate + src_o * gs + head * window * k64
            pb = beta + b_o * bs + head * window
            rem_v = v_arg - row.to(tl.int32)
            p_a = [h_l + src_o * ss, h_l + trk_o * ss, pv.to(u8), pk.to(u8)]
            p_b = [pg, pb, k_arg, v_arg, rem_v, sp, st, sn.to(tl.int32)]
            p_c = [norm, BK, OPT, dt_pair]
            tle_raw.call(_kda_lds_helper, p_a + p_b + p_c)
        else:
            cfg = (window, k_arg, v_arg, sp, st, sn, norm != 0)
            _resident_block(mem, ((sl, vl), slot_s), pos, cfg, False, BK, OPT)

    _kernel = _commit_kda_replayssm_spec_all_layers_kernel_v1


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
    """Replay each accepted prefix into the checkpoint in place."""
    data = (checkpoint_state, rawv_cache, rawk_cache, g_cache, beta_cache)
    state, rv, rk, gate, beta = data
    idx, acc = ssm_state_indices, accept_lens
    trk, trks = mamba_track_indices, mamba_steps_to_track
    has_trk = trk is not None
    r_ok = all(t.ndim == 5 for t in data[:4]) and beta.ndim == 4
    _require(r_ok and has_trk == (trks is not None), "Invalid rank/tracking")
    m_req, ish = (idx, acc, trk, trks) if has_trk else (idx, acc), idx.shape
    m_ok = idx.ndim == 1 and all(t.shape == ish for t in m_req)
    _require(m_ok and all(t.dtype in _INDEX_DTYPES for t in m_req), "Bad meta")
    layers, num_slots, hv, v, k = state.shape
    kh, win, dev = rk.shape[2], rv.shape[-2], state.device
    lsh = (layers, num_slots, hv, win)
    exp = ((*lsh, v), (layers, num_slots, kh, win, k), (*lsh, k), lsh)
    ok = all(t.dtype == torch.float32 for t in (state, gate, beta))
    ok = ok and rv.dtype in _RAW_DTYPES and rk.dtype in _RAW_DTYPES and kh > 0
    ok = ok and not (hv % kh) and tuple(t.shape for t in data[1:]) == exp
    _require(ok, "Incompatible cache dtypes or shapes")
    d_ok = state.is_cuda and all(t.device == dev for t in (*data, *m_req))
    _require(d_ok, f"All tensors must reside on the same GPU ({dev})")
    batch, min_slot = ish[0], max(0, int(null_block_id) + 1)
    if 0 in state.shape or not batch or not win or min_slot >= num_slots:
        return
    in_c = all(t.is_contiguous() or _inner_contiguous(t) for t in data)
    _require(in_c, "Inner dimensions (head, V, K) must be contiguous")
    _validate_writes(state, data[1:] + m_req)
    ok_l = max(layers, batch) <= _MAX_GRID
    _require(ok_l and max(num_slots, k, v, win) <= _INT32_MAX, "Grid limit")

    meta = (idx, acc, trk, trks) if has_trk else (idx, acc, idx, acc)
    sl, vl, kl, gl, bl = lay_s = tuple(t.stride(0) for t in data)
    ss, vs, ks, gs, bs = slot_s = tuple(t.stride(1) for t in data)
    m_strides = tuple(t.stride(0) for t in meta)
    norm_i = int(bool(use_qk_l2norm_in_kernel))
    ht_i, hpk, ns1, nl1 = int(has_trk), hv // kh, num_slots > 1, layers > 1
    lp = 0 if not nl1 else (sl // ss if ss > 0 and not sl % ss else -1)
    blp = 0 if not nl1 else (bl // bs if bs > 0 and not bl % bs else -1)
    vkg = (vl, kl, gl) == (lp * vs, lp * ks, lp * gs)
    pitch_ok = not nl1 or (lp >= 0 and blp >= 0 and vkg)
    or_s = (ss | gs | vs | ks) * ns1 | (sl | gl | vl | kl) * nl1
    misaligned = any(t.data_ptr() & 15 for t in data[:4])

    if k > 128 or not pitch_ok:
        rows, path, bku, opu, nw, ka, va = 8, 2, 0, 0, 4, k, v
    else:
        vec = 1 if (misaligned or k <= 8 or ((k | v | or_s) & 3)) else 4
        bk = 8 if k <= 8 else (64 if k <= 64 else 128)
        same_w = (rv.dtype == torch.float32) == (rk.dtype == torch.float32)
        rv_ok = rv.dtype == torch.float32 or not ((vs * ns1 | vl * nl1) & 7)
        rk_ok = rk.dtype == torch.float32 or not ((ks * ns1 | kl * nl1) & 7)
        # Small keys fit in registers and do not need the HIP helper.
        hip_ok = _VERSION == "v1" and vec == 4 and k > 16 and same_w and rv_ok
        if hip_ok and rk_ok:
            if k <= 32:
                bku, nw, rows = 32, 1, 32
                opu = 3 if (k == 32 and not (v & 31)) else 4
            else:
                bku, nw = (64, 2) if k <= 64 else (128, 4)
                opu, rows = (1 + (k != bku), 16) if not (v & 15) else (0, 8)
            ka, va, path = k, v, 0
        else:
            full = _VERSION == "v0" and vec == 4 and k == bk >= 64
            full = full and not (v & 15)
            bku, opu, nw = bk, vec, (1 if bk <= 64 else 2)
            rows = 16 if full else (8 if bk == 8 else bk // 16)
            ka, va, path = k // vec, v // vec, (0 if full else 1)

    tiles = 1 + (v - 1) // rows
    gx = tiles * hv
    _require(gx <= _INT32_MAX, "Head-tile grid exceeds int32 limit")
    kw = {"waves_per_eu": 4} if (_VERSION == "v1" and path == 0) else {}
    scalars = (win, min_slot, num_slots, tiles, hpk, ka, va, norm_i, ht_i)
    lay_a = lay_s if path == 2 else (lp, blp, 0, 0, 0)
    tail = (*lay_a, *slot_s, *m_strides, *scalars)
    if _VERSION == "v0":
        ptrs, offs = zip(*(_rebase(t) for t in data[:4]))
        args, grid = (*ptrs, beta, *meta, *offs, *tail), (gx, batch, layers)
    else:
        args, grid = (*data, *meta, *tail), (gx, layers, batch)
    _kernel[grid](
        *args, PATH=path, BK=bku, OPT=opu, num_warps=nw, num_stages=1, **kw
    )


__all__ = ["commit_kda_replayssm_spec_all_layers"]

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
import triton as tr
import triton.language as tl


@tr.jit
def _conv3d(
    X,
    C,
    Y,
    BC: tl.constexpr,
    T: tl.constexpr,
    TC: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OT: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    WL: tl.constexpr,
    HT: tl.constexpr,
    DL: tl.constexpr,
    TB: tl.constexpr,
    TF: tl.constexpr,
    BR: tl.constexpr,
    BW: tl.constexpr,
    BWO: tl.constexpr,
    BRo: tl.constexpr,
    BWo: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    NXB: tl.constexpr = (BC + TB - 1) // TB
    NFR: tl.constexpr = (TC + T + TF - 1) // TF
    NT: tl.constexpr = NXB * NFR
    HB: tl.constexpr = OH - H - HT
    NZF: tl.constexpr = DL + (OT - DL - TC - T)
    b = tl.arange(0, TB)
    f = tl.arange(0, TF)
    r = tl.arange(0, BR)
    c = tl.arange(0, BW)
    co = tl.arange(0, BWO)
    in_c = (c >= WL) & (c < WL + W)
    c_out = c < OW
    r_in = r < H
    co_ok = co < OW
    z2 = tl.zeros((TB, TF, BWO), dtype=Y.dtype.element_ty)
    Xp = X - (TC * H * W + WL)
    Cp = C - WL
    for wid in tl.range(pid, NT, nprog):
        ft = wid % NFR
        bt = wid // NFR
        f0 = ft * TF
        bb = bt * TB + b
        ff = f0 + f
        bm = bb < BC
        fm = ff < TC + T
        lm = (
            bm[:, None, None, None]
            & fm[None, :, None, None]
            & r_in[None, None, :, None]
            & in_c[None, None, None, :]
        )
        rc = r[None, None, :, None] * W + c[None, None, None, :]
        fo = ff[None, :, None, None] * (H * W)
        off = bb[:, None, None, None] * (TC * H * W) + fo + rc
        vc = tl.load(
            Cp + off, mask=lm & (ff < TC)[None, :, None, None], other=0
        )
        off = bb[:, None, None, None] * (T * H * W) + fo + rc
        vx = tl.load(
            Xp + off, mask=lm & (ff >= TC)[None, :, None, None], other=0
        )
        val = vc + vx
        out_off = (
            bb[:, None, None, None] * (OT * OH * OW)
            + (DL + ff)[None, :, None, None] * (OH * OW)
            + (HT + r)[None, None, :, None] * OW
            + c[None, None, None, :]
        )
        om = (
            bm[:, None, None, None]
            & fm[None, :, None, None]
            & r_in[None, None, :, None]
            & c_out[None, None, None, :]
        )
        tl.store(Y + out_off, val, mask=om)
        if HT + HB > 0:
            pl = bb[:, None] * OT + (DL + ff)[None, :]
            zbase = pl[:, :, None] * (OH * OW) + co[None, None, :]
            zmask = (
                bm[:, None, None] & fm[None, :, None] & co_ok[None, None, :]
            )
            for rr in tl.static_range(0, HT):
                tl.store(Y + zbase + rr * OW, z2, mask=zmask)
            for rr in tl.static_range(0, HB):
                tl.store(Y + zbase + (HT + H + rr) * OW, z2, mask=zmask)
    if NZF > 0:
        r_z = tl.arange(0, BRo)
        c_z = tl.arange(0, BWo)
        off_z = r_z[:, None] * OW + c_z[None, :]
        mz = (r_z < OH)[:, None] & (c_z < OW)[None, :]
        z3 = tl.zeros((BRo, BWo), dtype=Y.dtype.element_ty)
        NTZ: tl.constexpr = BC * NZF
        for q in tl.range(pid, NTZ, nprog):
            bcq = q // NZF
            zf = q - bcq * NZF
            to = zf + (zf >= DL).to(tl.int32) * (TC + T)
            tl.store(Y + (bcq * OT + to) * (OH * OW) + off_z, z3, mask=mz)


@tr.jit
def _pad(
    X,
    C,
    Y,
    N: tl.constexpr,
    CH: tl.constexpr,
    T: tl.constexpr,
    TC: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OT: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    WL: tl.constexpr,
    HT: tl.constexpr,
    DL: tl.constexpr,
    XS: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w = i % OW - WL
    h = i // OW % OH - HT
    t = i // (OW * OH) % OT - DL
    c = i // (OW * OH * OT) % CH
    b = i // (OW * OH * OT * CH)
    valid = (i < N) & (w >= 0) & (w < W) & (h >= 0) & (h < H)
    a = tl.load(
        X + b * XS[0] + c * XS[1] + (t - TC) * XS[2] + h * XS[3] + w * XS[4],
        valid & (t >= TC) & (t < TC + T),
        other=0,
    ).to(Y.dtype.element_ty)
    if TC > 0:
        z = tl.load(
            C + b * CS[0] + c * CS[1] + t * CS[2] + h * CS[3] + w * CS[4],
            valid & (t >= 0) & (t < TC),
            other=0,
        ).to(Y.dtype.element_ty)
        a = tl.where(t < TC, z, a)
    tl.store(Y + i, a, i < N)


def _pick_tile(bc, tc, t, br, bw):
    best = None
    for tb in (2, 4, 8, 16, 32):
        for tf in (2, 4, 8, 16):
            lanes = tb * tf * br * bw
            if lanes > 65536:
                continue
            nxb = (bc + tb - 1) // tb
            nfr = (tc + t + tf - 1) // tf
            work = nxb * nfr
            iters = (work + 47) // 48
            key = (iters, lanes, work, tb, tf)
            if best is None or key < best[0]:
                best = (key, tb, tf, work)
    return best[1], best[2], best[3]


def causal_conv3d_cat_pad(x, cache_x, padding):
    b, c, t, h, w = x.shape
    tc = cache_x.shape[2]
    wl, wr, ht, hb, front, back = padding
    ot = t + front + back
    oh = h + ht + hb
    ow = w + wl + wr
    xd = x.dtype
    cd = cache_x.dtype
    same = xd == cd
    out = torch.empty(
        (b, c, ot, oh, ow),
        dtype=xd if same else torch.promote_types(xd, cd),
        device=x.device,
    )
    n = b * c * ot * oh * ow
    if not n:
        return out
    dl = front - tc
    if (
        same
        and x.is_contiguous()
        and cache_x.is_contiguous()
        and tc > 0
        and dl >= 0
        and ht <= 4
        and hb <= 4
        and h >= 2
        and oh >= 2
        and ow >= 2
        and oh <= 64
        and ow <= 64
    ):
        br = tr.next_power_of_2(h)
        bw = tr.next_power_of_2(ow)
        tb, tf, work = _pick_tile(b * c, tc, t, br, bw)
        bwo = bw
        bro = tr.next_power_of_2(oh)
        bwo_z = tr.next_power_of_2(ow)
        nzf = dl + back
        if nzf > 0:
            work = max(work, b * c * nzf)
        grid = (min(48, work),)
        _conv3d.run(
            x,
            cache_x,
            out,
            b * c,
            t,
            tc,
            h,
            w,
            ot,
            oh,
            ow,
            wl,
            ht,
            dl,
            tb,
            tf,
            br,
            bw,
            bwo,
            bro,
            bwo_z,
            grid=grid,
            warmup=False,
            num_warps=1,
        )
        return out
    _pad.run(
        x,
        cache_x,
        out,
        n,
        c,
        t,
        tc,
        h,
        w,
        ot,
        oh,
        ow,
        wl,
        ht,
        dl,
        x.stride(),
        cache_x.stride(),
        512,
        grid=(n + 511 >> 9,),
        warmup=False,
    )
    return out


__all__ = ["causal_conv3d_cat_pad"]

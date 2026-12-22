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

"""Copy strided queries and pad index rows on Ascend."""

import math
import os

import torch
import triton
import triton.language as tl

__all__ = ["copy_q_and_pad_indices"]

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )

_CORE_CACHE: dict[int, int] = {}


def _num_vector_cores(device: torch.device) -> int:
    idx = (
        device.index
        if device.index is not None
        else torch.npu.current_device()
    )
    if idx not in _CORE_CACHE:
        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        _CORE_CACHE[idx] = props["num_vectorcore"]
    return _CORE_CACHE[idx]


def _opt_grid(eff_bytes: int, max_cores: int, max_units: int, c0: int) -> int:
    work_cores = math.isqrt(eff_bytes // c0) if eff_bytes > c0 else 1
    return max(1, min(max_cores, max_units, work_cores))


if _VERSION == "v0":

    _V0_DNS = (
        "n",
        "h",
        "d",
        "s0",
        "s1",
        "istride",
        "k",
        "p",
        "qjobs",
        "ijobs",
    )
    _V0_DNA = ("Q", "QOut", "I", "IOut", *_V0_DNS)

    @triton.jit(
        do_not_specialize=_V0_DNS, do_not_specialize_on_alignment=_V0_DNA
    )
    def _copy_q_and_pad_indices_kernel_v0(
        Q,
        QOut,
        I,
        IOut,
        n,
        h,
        d,
        s0: tl.int64,
        s1: tl.int64,
        istride: tl.int64,
        k,
        p,
        qjobs,
        ijobs,
        QH: tl.constexpr,
        QC: tl.constexpr,
        IR: tl.constexpr,
        IC: tl.constexpr,
        COPY_Q: tl.constexpr,
        OVL_Q: tl.constexpr,
    ):
        pid, nprogs = tl.program_id(0), tl.num_programs(0)
        h64, d64, p64 = h.to(tl.int64), d.to(tl.int64), p.to(tl.int64)
        ht, dt, it = tl.cdiv(h, QH), tl.cdiv(d, QC), tl.cdiv(p, IC)

        if COPY_Q:
            qb, qr = qjobs // nprogs, qjobs % nprogs
            q0 = pid * qb + tl.minimum(pid, qr)
            for job in range(q0, q0 + qb + tl.where(pid < qr, 1, 0)):
                rh = job // dt
                row64 = (rh // ht).to(tl.int64)
                head, col = (rh % ht) * QH, (job % dt) * QC
                dst = tl.make_block_ptr(
                    QOut + row64 * h64 * d64,
                    (h, d),
                    (d, 1),
                    (head, col),
                    (QH, QC),
                    (1, 0),
                )
                if OVL_Q:
                    h_off = head + tl.arange(0, QH)
                    c_off = col + tl.arange(0, QC)
                    q_ptrs = (
                        Q
                        + row64 * s0
                        + h_off[:, None].to(tl.int64) * s1
                        + c_off[None, :]
                    )
                    q_mask = (h_off[:, None] < h) & (c_off[None, :] < d)
                    tl.store(
                        dst,
                        tl.load(q_ptrs, mask=q_mask, other=0),
                        boundary_check=(0, 1),
                    )
                else:
                    src = tl.make_block_ptr(
                        Q + row64 * s0,
                        (h, d),
                        (s1, 1),
                        (head, col),
                        (QH, QC),
                        (1, 0),
                    )
                    qv = tl.load(
                        src, boundary_check=(0, 1), padding_option="zero"
                    )
                    tl.store(dst, qv, boundary_check=(0, 1))

        ib, ir_rem = ijobs // nprogs, ijobs % nprogs
        i0 = pid * ib + tl.minimum(pid, ir_rem)
        for job in range(i0, i0 + ib + tl.where(pid < ir_rem, 1, 0)):
            rows = (job // it) * IR + tl.arange(0, IR)
            cols = (job % it) * IC + tl.arange(0, IC)
            rows64, vr = rows.to(tl.int64), rows[:, None] < n
            i_ptrs = I + rows64[:, None] * istride + cols[None, :]
            iv = tl.load(i_ptrs, vr & (cols[None, :] < k), other=-1)
            tl.store(
                IOut + rows64[:, None] * p64 + cols[None, :],
                iv,
                vr & (cols[None, :] < p),
            )

    def _launch_v0(
        q: torch.Tensor,
        q_out: torch.Tensor,
        indices: torch.Tensor,
        i_out: torch.Tensor,
        copy_q: bool,
    ):
        n, h, d = q.shape
        k, p = indices.shape[1], i_out.shape[1]
        cores = _num_vector_cores(q.device)
        s0, s1 = q.stride()[:2]
        ovl_q = copy_q and s1 < d
        qh, qc = 32, 512
        if copy_q:
            qc = 64 if ovl_q else (1024 if d > 512 else 512)
            ir, ic = 8, 2048
        elif p <= 256:
            ir, ic = (4 if n <= 4 else 16), 256
        elif p <= 1024:
            ir, ic = 16, 1024
        else:
            ir, ic = 8, 2048
        qjobs = n * triton.cdiv(h, qh) * triton.cdiv(d, qc) if copy_q else 0
        ijobs = triton.cdiv(n, ir) * triton.cdiv(p, ic)
        if copy_q:
            grid = min(cores, max(qjobs, ijobs))
        else:
            grid = _opt_grid(n * (k + p) * 4, cores, ijobs, 4000)
        _copy_q_and_pad_indices_kernel_v0[(grid,)](
            q,
            q_out,
            indices,
            i_out,
            n,
            h,
            d,
            s0,
            s1,
            indices.stride(0),
            k,
            p,
            qjobs,
            ijobs,
            qh,
            qc,
            ir,
            ic,
            copy_q,
            ovl_q,
        )


if _VERSION == "v1":
    import triton.experimental.tle.language.dsa as tle_dsa

    _QM, _QD, _QD_T = tl.constexpr(32), tl.constexpr(512), tl.constexpr(64)
    _IT_ROW, _IT_COL = tl.constexpr(64), tl.constexpr(64)
    _PAD_ROW, _PAD_COL = tl.constexpr(64), tl.constexpr(256)
    _HM_MAX_ROW_ELEMS = tl.constexpr(8192)
    _TINY_SMALL_TILE = 256
    _TINY_WIDE_TILE = 4096
    _TINY_MAX_TILES = 4
    _SPLIT_DMA_BYTES_PER_CORE = 24576
    _SMALL_FUSED_BYTES_PER_CORE = 16384
    _V1_DNS = ("n", "h", "d", "s0", "s1", "istride", "k", "p", "g_q")
    _V1_DNA = ("Q", "QOut", "I", "IOut", *_V1_DNS)

    @triton.jit
    def _copy_q_tiles_v1(
        Q, QOut, n, h, d, s0, s1, g_q, pid, OVL_Q: tl.constexpr
    ):
        d64 = d.to(tl.int64)
        hd64 = h.to(tl.int64) * d64
        is_hm = ((s0 == d64) & (s1 > hd64) & (hd64 <= _HM_MAX_ROW_ELEMS)) | (
            (s1 == 0) & (s0 != 0)
        )
        is_flat = (~is_hm) & (s0 == h.to(tl.int64) * s1) & (s1 >= d64)
        q_outer = tl.where(is_hm, h, tl.where(is_flat, 1, n))
        q_mid = tl.where(is_hm, n, tl.where(is_flat, n * h, h))
        q_so = tl.where(is_hm, s1, tl.where(is_flat, 0, s0))
        q_sm = tl.where(is_hm, s0, s1)
        q_do = tl.where(is_hm, d64, tl.where(is_flat, 0, hd64))
        q_dm = tl.where(is_hm, hd64, d64)

        mt = tl.cdiv(q_mid, _QM)
        qjobs = q_outer * mt
        qb, qr = qjobs // g_q, qjobs % g_q
        q0 = pid * qb + tl.minimum(pid, qr)
        q1 = q0 + tl.where(pid < g_q, qb + tl.where(pid < qr, 1, 0), 0)

        if OVL_Q:
            # Overlapping rows require explicit pointer arithmetic.
            for c in range(0, d, _QD_T):
                c_off = c + tl.arange(0, _QD_T)
                cm = c_off[None, :] < d
                for job in range(q0, q1):
                    o = (job // mt).to(tl.int64)
                    m0 = (job % mt) * _QM
                    m_off = m0 + tl.arange(0, _QM)
                    q_ptrs = (
                        Q
                        + o * q_so
                        + m_off[:, None].to(tl.int64) * q_sm
                        + c_off[None, :]
                    )
                    qv = tl.load(
                        q_ptrs, mask=(m_off[:, None] < q_mid) & cm, other=0
                    )
                    dst = tl.make_block_ptr(
                        QOut + o * q_do,
                        (q_mid, d),
                        (q_dm, 1),
                        (m0, c),
                        (_QM, _QD_T),
                        (1, 0),
                    )
                    tl.store(dst, qv, boundary_check=(0, 1))
        else:
            c_full = (d // _QD) * _QD
            for c in range(0, c_full, _QD):
                for job in range(q0, q1):
                    o = (job // mt).to(tl.int64)
                    m0 = (job % mt) * _QM
                    src = tl.make_block_ptr(
                        Q + o * q_so,
                        (q_mid, d),
                        (q_sm, 1),
                        (m0, c),
                        (_QM, _QD),
                        (1, 0),
                    )
                    qv = tl.load(src, boundary_check=(0,))
                    tle_dsa.ascend.multibuffer(qv, 2)
                    dst = tl.make_block_ptr(
                        QOut + o * q_do,
                        (q_mid, d),
                        (q_dm, 1),
                        (m0, c),
                        (_QM, _QD),
                        (1, 0),
                    )
                    tl.store(dst, qv, boundary_check=(0,))
            for c in range(c_full, d, _QD_T):
                for job in range(q0, q1):
                    o = (job // mt).to(tl.int64)
                    m0 = (job % mt) * _QM
                    src_t = tl.make_block_ptr(
                        Q + o * q_so,
                        (q_mid, d),
                        (q_sm, 1),
                        (m0, c),
                        (_QM, _QD_T),
                        (1, 0),
                    )
                    qv_t = tl.load(src_t, boundary_check=(0, 1))
                    tle_dsa.ascend.multibuffer(qv_t, 2)
                    dst_t = tl.make_block_ptr(
                        QOut + o * q_do,
                        (q_mid, d),
                        (q_dm, 1),
                        (m0, c),
                        (_QM, _QD_T),
                        (1, 0),
                    )
                    tl.store(dst_t, qv_t, boundary_check=(0, 1))

    @triton.jit
    def _pad_indices_v1(
        I,
        IOut,
        n,
        istride,
        k,
        p,
        g_q,
        pid,
        nprogs,
        IR: tl.constexpr,
        IC: tl.constexpr,
        COPY_Q: tl.constexpr,
        PAD_MODE: tl.constexpr,
    ):
        p64 = p.to(tl.int64)
        # Use one masked pass for short rows, or separate copy and fill passes.
        if PAD_MODE == 0 and IR == 1:
            nt = tl.cdiv(p, IC)
            tr = (pid // nt).to(tl.int64)
            t_cols = (pid - (pid // nt) * nt) * IC + tl.arange(0, IC)
            t_val = tl.load(
                I + tr * istride + t_cols, mask=t_cols < k, other=-1
            )
            tl.store(IOut + tr * p64 + t_cols, t_val, mask=t_cols < p)
        else:
            g_i = (nprogs - g_q) if COPY_Q else nprogs
            ipid = tl.where(pid >= g_q, pid - g_q, 0) if COPY_Q else pid
            rb, rrem = n // g_i, n % g_i
            r0 = ipid * rb + tl.minimum(ipid, rrem)
            my_rows = rb + tl.where(ipid < rrem, 1, 0)
            rcnt = tl.where(pid >= g_q, my_rows, 0) if COPY_Q else my_rows
            if rcnt > 0:
                i_base = I + r0.to(tl.int64) * istride
                o_base = IOut + r0.to(tl.int64) * p64
                if PAD_MODE == 0:
                    for c in range(0, p, IC):
                        cols = c + tl.arange(0, IC)
                        mk, mp = cols[None, :] < k, cols[None, :] < p
                        for r in range(0, rcnt, IR):
                            rows = r + tl.arange(0, IR)
                            rm = rows[:, None] < rcnt
                            r64 = rows.to(tl.int64)
                            i_p = (
                                i_base + r64[:, None] * istride + cols[None, :]
                            )
                            o_p = o_base + r64[:, None] * p64 + cols[None, :]
                            v = tl.load(i_p, mask=rm & mk, other=-1)
                            tl.store(o_p, v, mask=rm & mp)
                else:
                    k_full = (k // IC) * IC
                    for c in range(0, k_full, IC):
                        for r in range(0, rcnt, IR):
                            src = tl.make_block_ptr(
                                i_base,
                                (rcnt, k),
                                (istride, 1),
                                (r, c),
                                (IR, IC),
                                (1, 0),
                            )
                            val = tl.load(src, boundary_check=(0,))
                            tle_dsa.ascend.multibuffer(val, 2)
                            dst = tl.make_block_ptr(
                                o_base,
                                (rcnt, k),
                                (p64, 1),
                                (r, c),
                                (IR, IC),
                                (1, 0),
                            )
                            tl.store(dst, val, boundary_check=(0,))
                    for c in range(k_full, k, _IT_COL):
                        for r in range(0, rcnt, _IT_ROW):
                            src_t = tl.make_block_ptr(
                                i_base,
                                (rcnt, k),
                                (istride, 1),
                                (r, c),
                                (_IT_ROW, _IT_COL),
                                (1, 0),
                            )
                            val_t = tl.load(src_t, boundary_check=(0, 1))
                            tle_dsa.ascend.multibuffer(val_t, 2)
                            dst_t = tl.make_block_ptr(
                                o_base,
                                (rcnt, k),
                                (p64, 1),
                                (r, c),
                                (_IT_ROW, _IT_COL),
                                (1, 0),
                            )
                            tl.store(dst_t, val_t, boundary_check=(0, 1))
                    neg1 = tl.full((_PAD_ROW, _PAD_COL), -1, tl.int32)
                    for c in range(k, p, _PAD_COL):
                        for r in range(0, rcnt, _PAD_ROW):
                            dst_p = tl.make_block_ptr(
                                o_base,
                                (rcnt, p),
                                (p64, 1),
                                (r, c),
                                (_PAD_ROW, _PAD_COL),
                                (1, 0),
                            )
                            tl.store(dst_p, neg1, boundary_check=(0, 1))

    @triton.jit(
        do_not_specialize=_V1_DNS, do_not_specialize_on_alignment=_V1_DNA
    )
    def _copy_q_and_pad_indices_kernel_v1(
        Q,
        QOut,
        I,
        IOut,
        n,
        h,
        d,
        s0: tl.int64,
        s1: tl.int64,
        istride: tl.int64,
        k,
        p,
        g_q,
        IR: tl.constexpr,
        IC: tl.constexpr,
        COPY_Q: tl.constexpr,
        PAD_MODE: tl.constexpr,
        OVL_Q: tl.constexpr,
    ):
        pid, nprogs = tl.program_id(0), tl.num_programs(0)

        if COPY_Q:
            _copy_q_tiles_v1(Q, QOut, n, h, d, s0, s1, g_q, pid, OVL_Q)
        _pad_indices_v1(
            I,
            IOut,
            n,
            istride,
            k,
            p,
            g_q,
            pid,
            nprogs,
            IR,
            IC,
            COPY_Q,
            PAD_MODE,
        )

    def _pick_2d_tile(p: int) -> tuple[int, int]:
        if p <= 256:
            return 32, 256
        if p <= 1024:
            return 16, 1024
        return 4, 4096

    def _pick_split_tile(k: int) -> tuple[int, int]:
        # Keep each int32 tile within 64 KiB.
        if k >= 2048:
            return 8, 2048
        if k >= 1024:
            return 16, 1024
        return 32, 512

    def _index_grid(n, k, p, cores, i_bytes, overlap, split):
        if split:
            scale = 4000 if p <= 512 else 9500
            return _opt_grid(i_bytes, cores, n, scale), _pick_split_tile(k)
        tile = _TINY_SMALL_TILE if p <= _TINY_SMALL_TILE else _TINY_WIDE_TILE
        tiles = n * triton.cdiv(p, tile)
        if not overlap and tiles <= _TINY_MAX_TILES and p <= 2 * tile:
            return tiles, (1, tile)
        return _opt_grid(i_bytes, cores, n, 6000), _pick_2d_tile(p)

    def _fused_grid(q, cores, i_bytes):
        """Partition vector cores between query and index tiles."""
        n, h, d = q.shape
        s0, s1 = q.stride()[:2]
        is_hm = (
            s0 == d and s1 > h * d and h * d <= _HM_MAX_ROW_ELEMS.value
        ) or (s1 == 0 and s0 != 0)
        is_flat = (not is_hm) and (s0 == h * s1 and s1 >= d)
        ovl_q = (s0 if is_hm else s1) < d
        q_outer = h if is_hm else (1 if is_flat else n)
        q_mid = n if is_hm else (n * h if is_flat else h)
        qjobs = q_outer * triton.cdiv(q_mid, _QM.value)
        q_eff = n * h * d * (12 if (d & 15) != 0 else 4)
        i_eff = i_bytes * 2
        is_small_fused = (q_eff + i_eff) < cores * _SMALL_FUSED_BYTES_PER_CORE

        if is_small_fused:
            g_q = max(1, min(8, qjobs))
            g_i = max(1, min(4, n, cores - g_q))
        else:
            g_tot = max(2, _opt_grid(q_eff + i_eff, cores, qjobs + n, 6000))
            q_share = round(g_tot * q_eff / max(1, q_eff + i_eff))
            g_q = max(1, min(g_tot - 1, qjobs, q_share))
            g_i = max(1, min(g_tot - g_q, n))
        return g_q, g_i, ovl_q, not is_small_fused

    def _launch_v1(
        q: torch.Tensor,
        q_out: torch.Tensor,
        indices: torch.Tensor,
        i_out: torch.Tensor,
        copy_q: bool,
    ):
        n, h, d = q.shape
        k, p = indices.shape[1], i_out.shape[1]
        cores = _num_vector_cores(q.device)
        istride = indices.stride(0)
        i_bytes = n * (k + p) * 4
        overlap = istride < k
        split = not overlap and i_bytes >= cores * _SPLIT_DMA_BYTES_PER_CORE
        if copy_q:
            g_q, g_i, ovl_q, multibuffer = _fused_grid(q, cores, i_bytes)
            ir, ic = _pick_split_tile(k) if split else _pick_2d_tile(p)
        else:
            g_q, ovl_q, multibuffer = 0, False, split
            g_i, (ir, ic) = _index_grid(
                n, k, p, cores, i_bytes, overlap, split
            )

        options = dict(multibuffer=multibuffer, unit_flag=True)
        if multibuffer:
            options["limit_auto_multi_buffer_of_local_buffer"] = "no-limit"
        _copy_q_and_pad_indices_kernel_v1[(g_q + g_i,)](
            q,
            q_out,
            indices,
            i_out,
            n,
            h,
            d,
            q.stride(0),
            q.stride(1),
            istride,
            k,
            p,
            g_q,
            ir,
            ic,
            copy_q,
            int(split),
            ovl_q,
            **options,
        )


def can_copy_q_and_pad_indices(
    q: torch.Tensor,
    indices: torch.Tensor,
    padded_width: int,
) -> bool:
    return bool(
        q.device.type == "npu"
        and q.device == indices.device
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.stride(2) == 1
        and indices.dtype == torch.int32
        and indices.ndim == 2
        and indices.stride(1) == 1
        and q.shape[0] == indices.shape[0]
        and q.shape[1] > 0
        and q.shape[2] > 0
        and indices.shape[1] > 0
        and padded_width > indices.shape[1]
    )


def copy_q_and_pad_indices(
    q: torch.Tensor,
    indices: torch.Tensor,
    padded_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not can_copy_q_and_pad_indices(q, indices, padded_width):
        raise ValueError(
            "unsupported Q/indices layout for fused decode-input copy"
        )
    n, copy_q = q.shape[0], not q.is_contiguous()
    q_out = q.new_empty(q.shape) if copy_q else q
    i_out = indices.new_empty((n, padded_width))
    if n:
        launch = _launch_v1 if _VERSION == "v1" else _launch_v0
        launch(q, q_out, indices, i_out, copy_q)
    return q_out, i_out

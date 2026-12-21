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

"""Split query lengths across context-parallel ranks in round-robin order."""

import os

import torch
import triton
import triton.language as tl

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )

_FAST_KW = {"unit_flag": True, "disable_auto_inject_block_sync": True}
_MAX_CP_SIZE = (1 << 31) - 1
_HALF_DB_I32, _DB_I32 = 4, 8
_VEC_REG_I32, _UB_SIMD_MAX_I32 = 64, 128
# The largest sum of 128 remainders plus bias fits exactly in FP32.
_FP32_EXACT_CP_LIMIT = 1 << 16
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_DNS_ALIGN = ("q", "out")
_DNS_COMMON = ("q", "out", "n", "bias", "cp_arg", "q_st")


def _resolve_cp_config(cp_size, rank) -> tuple[int, int]:
    if cp_size is None or rank is None:
        from sglang.srt.layers import dp_attention

        if hasattr(dp_attention, "get_attention_cp_size"):
            d_cp = dp_attention.get_attention_cp_size()
            d_rk = dp_attention.get_attention_cp_rank()
        else:
            par = dp_attention.get_parallel()
            d_cp, d_rk = par.attn_cp_size, par.attn_cp_rank
        cp_size = d_cp if cp_size is None else cp_size
        rank = d_rk if rank is None else rank
    cp_val, rank_val = int(cp_size), int(rank)
    if not (0 <= rank_val < cp_val <= _MAX_CP_SIZE):
        raise ValueError(f"Invalid cp_size={cp_val}, rank={rank_val}")
    return cp_val, rank_val


def _validate_extend_seqs(extend_seqs) -> None:
    if not isinstance(extend_seqs, torch.Tensor):
        raise TypeError("extend_seqs must be a torch.Tensor")
    if extend_seqs.ndim == 0:
        raise TypeError("len() of a 0-d tensor")
    if extend_seqs.ndim != 1:
        raise ValueError(f"extend_seqs must be 1-D, got {extend_seqs.ndim}")
    if extend_seqs.dtype not in _INT_DTYPES:
        raise TypeError(f"Unsupported extend_seqs dtype: {extend_seqs.dtype}")


def _split_cpu(extend_seqs, cp_size, cp_rank):
    extra_seq = 0
    q_seqs = []
    for cur_len in extend_seqs:
        cur_len = int(cur_len) + extra_seq
        cur_seq = cur_len // cp_size + int(cur_len % cp_size > cp_rank)
        q_seqs.append(cur_seq)
        extra_seq = cur_len - cur_seq * cp_size
    bs_idx = [i for i, x in enumerate(q_seqs) if x > 0]
    q_seqs = [q_len for q_len in q_seqs if q_len > 0]
    return q_seqs, bs_idx


@triton.jit
def _pack64(lo, hi):
    z64 = tl.full((), 0, tl.int64)
    return ((lo + z64) & 0xFFFFFFFF) | ((hi + z64) << 32)


@triton.jit
def _step_rr(raw, ph, msk, csh):
    ac = ph + (raw & msk)
    return (raw >> csh) + (ac >> csh), ac & msk


@triton.jit
def _compact4(q0, q1, q2, q3):
    t1, t2, t3 = _pack64(q1, 1), _pack64(q2, 2), _pack64(q3, 3)
    p0, cnt = _pack64(q0, 0), (q0 > 0).to(tl.int32)
    p0, p1 = tl.where(cnt == 0, t1, p0), t1
    cnt += (q1 > 0).to(tl.int32)
    p0 = tl.where(cnt == 0, t2, p0)
    p1, p2 = tl.where(cnt == 1, t2, p1), t2
    cnt += (q2 > 0).to(tl.int32)
    p0 = tl.where(cnt == 0, t3, p0)
    p1 = tl.where(cnt == 1, t3, p1)
    p2 = tl.where(cnt == 2, t3, p2)
    return p0, p1, p2, t3, cnt + (q3 > 0).to(tl.int32)


@triton.jit
def _push(a, b, c, d, e, f, g, cnt, qt, idx: tl.constexpr):
    tk = _pack64(qt, idx)
    a, b = tl.where(cnt == 0, tk, a), tl.where(cnt == 1, tk, b)
    c, d = tl.where(cnt == 2, tk, c), tl.where(cnt == 3, tk, d)
    e, f = tl.where(cnt == 4, tk, e), tl.where(cnt == 5, tk, f)
    return (
        a,
        b,
        c,
        d,
        e,
        f,
        tl.where(cnt == 6, tk, g),
        cnt + (qt > 0).to(tl.int32),
    )


@triton.jit
def _pair_lo_hi(pa, pb):
    lo = _pack64(pa.to(tl.int32), pb.to(tl.int32))
    hi = _pack64((pa >> 32).to(tl.int32), (pb >> 32).to(tl.int32))
    return tl.join(lo, hi)


@triton.jit
def _small_datablock_split(q, out, n, bias, csh):
    """Pack up to eight length and request ID pairs into a single store."""
    q64 = q.to(tl.int64).to(tl.pointer_type(tl.int64))
    o64 = out.to(tl.int64).to(tl.pointer_type(tl.int64))
    msk = (1 << csh) - 1
    if n == 1:
        cur = tl.load(q)
        qty = (cur >> csh) + ((bias + (cur & msk)) >> csh)
        if qty > 0:
            tl.store(o64, qty.to(tl.int64) & 0xFFFFFFFF)
    else:
        w0 = tl.load(q64)
        c0, c1, c2, c3 = w0.to(tl.int32), (w0 >> 32).to(tl.int32), 0, 0
        if n >= 4:
            w1 = tl.load(q64 + 1)
            c2, c3 = w1.to(tl.int32), (w1 >> 32).to(tl.int32)
        elif n == 3:
            c2 = tl.load(q + 2)
        q0, r0 = _step_rr(c0, bias, msk, csh)
        q1, r1 = _step_rr(c1, r0, msk, csh)
        q2, r2 = _step_rr(c2, r1, msk, csh)
        q3, r3 = _step_rr(c3, r2, msk, csh)
        a, b, c, d, cnt = _compact4(q0, q1, q2, q3)
        if n <= 4:
            if cnt > 0:
                u = tl.join(_pair_lo_hi(a, b), _pair_lo_hi(c, d))
                tl.store(o64 + tl.arange(0, 4), tl.reshape(u, (4,)))
        else:
            # Missing entries preserve the phase and contribute no tokens.
            c4, c5, c6, c7 = 0, 0, 0, 0
            if n >= 6:
                w2 = tl.load(q64 + 2)
                c4, c5 = w2.to(tl.int32), (w2 >> 32).to(tl.int32)
            elif n == 5:
                c4 = tl.load(q + 4)
            if n == 8:
                w3 = tl.load(q64 + 3)
                c6, c7 = w3.to(tl.int32), (w3 >> 32).to(tl.int32)
            elif n == 7:
                c6 = tl.load(q + 6)
            q4, r4 = _step_rr(c4, r3, msk, csh)
            q5, r5 = _step_rr(c5, r4, msk, csh)
            q6, r6 = _step_rr(c6, r5, msk, csh)
            q7, _ = _step_rr(c7, r6, msk, csh)
            z64 = tl.full((), 0, tl.int64)
            e, f, g = z64, z64, z64
            a, b, c, d, e, f, g, cnt = _push(a, b, c, d, e, f, g, cnt, q4, 4)
            a, b, c, d, e, f, g, cnt = _push(a, b, c, d, e, f, g, cnt, q5, 5)
            a, b, c, d, e, f, g, cnt = _push(a, b, c, d, e, f, g, cnt, q6, 6)
            a, b, c, d, e, f, g, cnt = _push(a, b, c, d, e, f, g, cnt, q7, 7)
            if cnt > 0:
                h = _pack64(q7, 7)
                u02 = tl.join(_pair_lo_hi(a, b), _pair_lo_hi(e, f))
                u13 = tl.join(_pair_lo_hi(c, d), _pair_lo_hi(g, h))
                v8 = tl.join(tl.reshape(u02, (4,)), tl.reshape(u13, (4,)))
                tl.store(o64 + tl.arange(0, 8), tl.reshape(v8, (8,)))


@triton.jit
def _ps2d_pipe_v(rem_f, TILE: tl.constexpr):
    """Scan groups of eight, then add the prefix of the row sums."""
    ROWS: tl.constexpr = TILE // 8
    x, cf = tl.reshape(rem_f, (ROWS, 8)), tl.arange(0, 8).to(tl.float32)
    rf = tl.arange(0, ROWS).to(tl.float32)
    intra = tl.sum(
        tl.where(cf[None, :, None] >= cf[None, None, :], x[:, None, :], 0.0),
        axis=2,
    )
    rs = tl.sum(x, axis=1)
    roff = tl.sum(tl.where(rf[:, None] > rf[None, :], rs[None, :], 0.0), 1)
    return tl.reshape(intra + roff[:, None], (TILE,))


@triton.jit
def _tile_prefix_qty(q_ptr, n, bias, csh, TILE: tl.constexpr):
    cp_size, lane = 1 << csh, tl.arange(0, TILE)
    cp_f = cp_size.to(tl.float32)
    inv_cp = 1.0 / cp_f
    if n == TILE:
        vals = tl.load(q_ptr + lane)
    else:
        vals = tl.load(q_ptr + lane, mask=lane < n, other=cp_size)
    rem_f = (vals & (cp_size - 1)).to(tl.float32)
    s_cur = _ps2d_pipe_v(rem_f, TILE) + bias.to(tl.float32)
    carry = (s_cur * inv_cp).to(tl.int32) - ((s_cur - rem_f) * inv_cp).to(
        tl.int32
    )
    return cp_f, lane, vals, (vals >> csh) + carry


@triton.jit
def _general_serial_split(q_ptr, out_ptr, n, bias, cp_val, q_stride):
    """Split strided inputs or lengths outside the vector path."""
    ol_ty: tl.constexpr = out_ptr.dtype.element_ty
    EB: tl.constexpr = ol_ty.primitive_bitwidth // 8
    ids_b = (n.to(tl.int64) * EB + 3) & ~3
    oi_ptr = (out_ptr.to(tl.int64) + ids_b).to(tl.pointer_type(tl.int32))
    dst, phase = 0, bias.to(tl.int64)
    cp64, st64 = cp_val.to(tl.int64), q_stride.to(tl.int64)
    for i in range(n):
        raw = tl.load(q_ptr + i.to(tl.int64) * st64).to(tl.int64)
        whole = raw // cp64
        rsum = phase + (raw - whole * cp64)
        carry = rsum // cp64
        qty, phase = whole + carry, rsum - carry * cp64
        if qty > 0:
            tl.store(out_ptr + dst, qty.to(ol_ty))
            tl.store(oi_ptr + dst, i.to(tl.int32))
            dst += 1


@triton.jit
def _gather_i32(src, idx):
    return tl.gather(src.to(tl.float32, bitcast=True), idx, 0).to(
        tl.int32, bitcast=True
    )


@triton.jit
def _simd_tile_split_v0(q_ptr, out_ptr, n, bias, csh, TILE: tl.constexpr):
    STEPS: tl.constexpr = 6 if TILE == 64 else 7
    cp_f, lane, vals, raw_qty = _tile_prefix_qty(q_ptr, n, bias, csh, TILE)
    if tl.min(vals.to(tl.float32), 0) >= cp_f:
        tl.store(out_ptr + lane, raw_qty)
        tl.store(out_ptr + TILE + lane, lane)
    else:
        if n == TILE:
            qty = raw_qty
        else:
            valid_f = lane.to(tl.float32) < n.to(tl.float32)
            qty = raw_qty & (-(valid_f.to(tl.int32)))
        kf = (qty.to(tl.float32) > 0.0).to(tl.float32)
        ranks = _ps2d_pipe_v(kf, TILE).to(tl.int32)
        last = tl.full((TILE,), -1, tl.int32)
        for lv in tl.static_range(STEPS):
            pr = last + (TILE >> (lv + 1))
            last = tl.where(_gather_i32(ranks, pr) <= lane, pr, last)
        sidx = (last + 1) & (TILE - 1)
        tl.store(out_ptr + lane, _gather_i32(qty, sidx))
        tl.store(out_ptr + TILE + lane, sidx)


@triton.jit(
    do_not_specialize=_DNS_COMMON, do_not_specialize_on_alignment=_DNS_ALIGN
)
def _nsa_cp_round_robin_split_q_seqs_kernel_v0(
    q,
    out,
    n,
    bias,
    cp_arg,
    q_st=1,
    MODE: tl.constexpr = 0,
    TILE: tl.constexpr = 64,
):
    if MODE == 0:
        _small_datablock_split(q, out, n, bias, cp_arg)
    elif MODE == 1:
        _simd_tile_split_v0(q, out, n, bias, cp_arg, TILE)
    else:
        _general_serial_split(q, out, n, bias, cp_arg, q_st)


if _VERSION == "v1":
    import triton.experimental.tle.language.dsa as dsa
    import triton.experimental.tle.language.raw as tle_raw

    _CMP_W = tl.constexpr(256)
    _MW, _GT = tl.constexpr(8), tl.constexpr(1)

    @triton.jit
    def _simd_tile_split_v1(q_ptr, out_ptr, n, bias, csh, TILE: tl.constexpr):
        DST_W: tl.constexpr = 2 * TILE
        REP: tl.constexpr = 256 // TILE
        cp_f, lane, vals, raw_qty = _tile_prefix_qty(q_ptr, n, bias, csh, TILE)
        pair_u = dsa.to_tensor(dsa.alloc([DST_W], tl.int32, dsa.ascend.UB))
        if tl.min(vals.to(tl.float32), 0) >= cp_f:
            pair_u = dsa.insert_slice(pair_u, raw_qty, [0], [TILE], [1])
            pair_u = dsa.insert_slice(pair_u, lane, [TILE], [TILE], [1])
            tl.store(out_ptr + tl.arange(0, DST_W), pair_u)
        else:
            if n == TILE:
                qty = raw_qty
            else:
                valid_f = lane.to(tl.float32) < n.to(tl.float32)
                qty = raw_qty & (-(valid_f.to(tl.int32)))
            mdst = dsa.to_tensor(dsa.alloc([_MW], tl.uint32, dsa.ascend.UB))
            cdst = dsa.to_tensor(dsa.alloc([1], tl.int64, dsa.ascend.UB))
            pad = tl.reshape(
                tl.broadcast_to(qty.to(tl.float32)[None, :], (REP, TILE)),
                (_CMP_W,),
            )
            # Compact lengths and request IDs with the same mask.
            bm = tle_raw.call(
                "ascend_compare_scalar", pad, 0.0, _GT, _CMP_W, out=mdst
            )
            p_qty, hw_cnt = tle_raw.call(
                "ascend_gather_mask_custom_pattern",
                qty,
                bm,
                True,
                TILE,
                1,
                1,
                0,
                0,
                out=[qty, cdst],
            )
            p_ids, _ = tle_raw.call(
                "ascend_gather_mask_custom_pattern",
                lane,
                bm,
                True,
                TILE,
                1,
                1,
                0,
                0,
                out=[lane, cdst],
            )
            pair_u = dsa.insert_slice(pair_u, p_qty, [0], [TILE], [1])
            pair_u = dsa.insert_slice(pair_u, p_ids, [TILE], [TILE], [1])
            tl.store(out_ptr + tl.arange(0, DST_W), pair_u)

    @triton.jit(
        do_not_specialize=_DNS_COMMON,
        do_not_specialize_on_alignment=_DNS_ALIGN,
    )
    def _nsa_cp_round_robin_split_q_seqs_kernel_v1(
        q,
        out,
        n,
        bias,
        cp_arg,
        q_st=1,
        MODE: tl.constexpr = 0,
        TILE: tl.constexpr = 64,
    ):
        if MODE == 0:
            _small_datablock_split(q, out, n, bias, cp_arg)
        elif MODE == 1:
            _simd_tile_split_v1(q, out, n, bias, cp_arg, TILE)
        else:
            _general_serial_split(q, out, n, bias, cp_arg, q_st)


def _packed_output(x: torch.Tensor, capacity: int):
    """Return the length buffer and the int32 ID view sharing its storage."""
    if x.dtype is torch.int32:
        buf = x.new_empty(2 * capacity)
        return buf, buf[capacity:]
    # The kernel aligns IDs to four bytes, including for 8- and 16-bit lengths.
    id_offset = (capacity * x.element_size() + 3) & ~3
    size = (id_offset + capacity * 4 + 7) & ~7
    buf = x.new_empty(size, dtype=torch.int8)
    return buf.view(x.dtype), buf[id_offset:].view(torch.int32)


def _vector_tile(x, n, stride, cp_size):
    """Zero selects the serial path. Other sizes include padded lanes."""
    if (
        x.dtype is not torch.int32
        or cp_size & (cp_size - 1)
        or cp_size > _FP32_EXACT_CP_LIMIT
        or stride != 1
        or x.data_ptr() & 31
        or n > _UB_SIMD_MAX_I32
    ):
        return 0
    if n == 1:
        return 1
    if n <= _DB_I32:
        return _HALF_DB_I32 if n <= _HALF_DB_I32 else _DB_I32
    return _VEC_REG_I32 if n <= _VEC_REG_I32 else _UB_SIMD_MAX_I32


def nsa_cp_round_robin_split_q_seqs(
    extend_seqs_cpu, extend_seqs: torch.Tensor, cp_size=None, rank=None
) -> tuple[list[int], torch.Tensor, list[int], torch.Tensor]:
    """Return nonempty lengths and request IDs on the host and device."""
    _validate_extend_seqs(extend_seqs)
    cp_val, rank_val = _resolve_cp_config(cp_size, rank)
    bias = cp_val - 1 - rank_val
    host_lens, host_ids = _split_cpu(extend_seqs_cpu, cp_val, rank_val)
    if extend_seqs.device.type == "cpu":
        lengths, ids = _split_cpu(extend_seqs.tolist(), cp_val, rank_val)
        return (
            host_lens,
            extend_seqs.new_tensor(lengths),
            host_ids,
            extend_seqs.new_tensor(ids, dtype=torch.int32),
        )

    n = extend_seqs.shape[0]
    if not n:
        empty_ids = extend_seqs.new_empty(0, dtype=torch.int32)
        return host_lens, extend_seqs.new_empty(0), host_ids, empty_ids

    kept = len(host_lens)
    stride = 1 if extend_seqs.is_contiguous() else extend_seqs.stride(0)
    tile = _vector_tile(extend_seqs, n, stride, cp_val)
    out_lens, out_ids = _packed_output(extend_seqs, tile or n)
    if tile:
        # Both vector modes take log2(cp_size). Serial mode takes cp_size.
        args = (extend_seqs, out_lens, n, bias, cp_val.bit_length() - 1)
        if tile > _DB_I32:
            args += (1, 1, tile)
    else:
        args = (extend_seqs, out_lens, n, bias, cp_val, stride, 2)

    if _VERSION == "v0":
        _nsa_cp_round_robin_split_q_seqs_kernel_v0[(1,)](*args, **_FAST_KW)
    else:
        _nsa_cp_round_robin_split_q_seqs_kernel_v1[(1,)](*args, **_FAST_KW)
    return host_lens, out_lens[:kept], host_ids, out_ids[:kept]


__all__ = ["nsa_cp_round_robin_split_q_seqs"]

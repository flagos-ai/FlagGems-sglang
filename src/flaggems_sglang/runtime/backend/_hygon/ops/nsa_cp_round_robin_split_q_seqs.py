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

# Hygon gfx936 hardware Wave64 width (32-bit dword and 64-bit dwordx2/lane).
_WAVE_WIDTH = 64
_PAIR_WIDTH = 2 * _WAVE_WIDTH
_WAVE_SIZE = tl.constexpr(_WAVE_WIDTH)
_WAVE_LAST = tl.constexpr(_WAVE_WIDTH - 1)
_GRID_1 = (1,)
_MAX_CP_SIZE = (1 << 31) - 1
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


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
def _ctz_pow2_u32(x):
    """Return the integer log2 of a power of two without a float cast."""
    s16 = tl.where(x >= (1 << 16), 16, 0).to(tl.uint32)
    s8 = tl.where((x >> s16) >= (1 << 8), s16 + 8, s16)
    s4 = tl.where((x >> s8) >= (1 << 4), s8 + 4, s8)
    s2 = tl.where((x >> s4) >= (1 << 2), s4 + 2, s4)
    return tl.where((x >> s2) >= 2, s2 + 1, s2)


@triton.jit
def _serial_nonpow2_split(
    in_ptr, out_lens_ptr, out_ids_ptr, n, in_stride: tl.int64, cp_size, bias
):
    # Accumulate remainders separately to avoid overflowing the length.
    out_ty: tl.constexpr = out_lens_ptr.dtype.element_ty
    acc_ty: tl.constexpr = tl.uint64 if out_ty == tl.int64 else tl.uint32
    cp_u = cp_size.to(tl.uint32)
    cp_acc = cp_u.to(acc_ty)
    ph, dst = bias.to(tl.uint32), 0
    for idx in range(n):
        raw = tl.load(in_ptr + idx.to(tl.int64) * in_stride).to(acc_ty)
        whole = raw // cp_acc
        rsum = ph + (raw - whole * cp_acc).to(tl.uint32)
        wrap = rsum >= cp_u
        qty = whole + wrap.to(acc_ty)
        ph = tl.where(wrap, rsum - cp_u, rsum)
        keep = qty > 0
        tl.store(out_lens_ptr + dst, qty.to(out_ty), mask=keep)
        tl.store(out_ids_ptr + dst, idx, mask=keep)
        dst += keep.to(tl.int32)


_DNS_V0 = (
    "in_ptr",
    "out_lens_ptr",
    "out_ids_ptr",
    "n",
    "in_stride",
    "cp_size",
    "bias",
)


@triton.jit(
    do_not_specialize=_DNS_V0,
    do_not_specialize_on_alignment=("in_ptr", "out_lens_ptr", "out_ids_ptr"),
)
def _nsa_cp_round_robin_split_q_seqs_kernel_v0(
    in_ptr, out_lens_ptr, out_ids_ptr, n, in_stride: tl.int64, cp_size, bias
):
    out_ty: tl.constexpr = out_lens_ptr.dtype.element_ty
    acc_ty: tl.constexpr = tl.uint64 if out_ty == tl.int64 else tl.uint32
    cp_u = cp_size.to(tl.uint32)
    if (cp_u & (cp_u - 1)) == 0:
        cp_mask = cp_u - 1
        cp_shift = _ctz_pow2_u32(cp_u).to(acc_ty)
        phase, base, lane = bias.to(tl.uint32), 0, tl.arange(0, _WAVE_SIZE)
        for start in range(0, n, _WAVE_SIZE):
            idx = start + lane
            valid = idx < n
            offs = idx.to(tl.int64) * in_stride
            raw = tl.load(in_ptr + offs, mask=valid, other=0).to(acc_ty)
            rem = raw.to(tl.uint32) & cp_mask
            # A power-of-two modulus preserves the low bits after wraparound.
            end_p = (tl.cumsum(rem, 0) + phase) & cp_mask
            qty = (raw >> cp_shift) + (end_p < rem).to(acc_ty)
            keep = (valid & (qty > 0)).to(tl.int32)
            dst = base + tl.cumsum(keep, 0) - 1
            tl.store(out_lens_ptr + dst, qty.to(out_ty), mask=keep != 0)
            tl.store(out_ids_ptr + dst, idx, mask=keep != 0)
            if start + _WAVE_SIZE < n:
                last = lane == _WAVE_LAST
                phase = tl.sum(tl.where(last, end_p, 0), 0)
                base = tl.sum(tl.where(last, dst + 1, 0), 0)
    else:
        _serial_nonpow2_split(
            in_ptr, out_lens_ptr, out_ids_ptr, n, in_stride, cp_size, bias
        )


if _VERSION == "v1":
    from triton.experimental.tle.language import gpu as tle_gpu

    _DNS_V1 = ("in_ptr", "out_ptr", "n", "cp_arg", "bias", "in_stride")

    @triton.jit
    def _pow2_single_wave_i32(in_ptr, out_ptr, n, cp_mask, csh, bias):
        """Process up to one Wave64 in a single loop-free pass."""
        lane = tle_gpu.set_layout(
            tl.arange(0, _WAVE_SIZE)[None, :],
            tle_gpu.BlockEncoding([1, 1], [1, _WAVE_SIZE], [1, 1], [1, 0]),
        )
        out_ids_ptr = out_ptr + n
        valid = lane < n
        raw = tl.load(in_ptr + lane, mask=valid, other=0).to(tl.uint32)
        rem = raw & cp_mask
        end_p = (tl.cumsum(rem, 1) + bias.to(tl.uint32)) & cp_mask
        qty = (raw >> csh) + (end_p < rem).to(tl.uint32)
        # Skip the second prefix scan when all active requests are kept.
        if tl.min((~valid | (qty > 0)).to(tl.int32)) != 0:
            tl.store(out_ptr + lane, qty.to(tl.int32), mask=valid)
            tl.store(out_ids_ptr + lane, lane, mask=valid)
        else:
            keep = (valid & (qty > 0)).to(tl.int32)
            dst = tl.cumsum(keep, 1) - 1
            tl.store(out_ptr + dst, qty.to(tl.int32), mask=keep != 0)
            tl.store(out_ids_ptr + dst, lane, mask=keep != 0)

    @triton.jit
    def _pow2_paired_wave_i32(in_ptr, out_ptr, n, cp_mask, csh, bias):
        """Process 65..128 requests in one loop-free Wave64 dwordx2 pass."""
        lane = tle_gpu.set_layout(
            tl.arange(0, _WAVE_SIZE)[None, :],
            tle_gpu.BlockEncoding([1, 1], [1, _WAVE_SIZE], [1, 1], [1, 0]),
        )
        cap = (n + 1) & ~1
        out_ids_ptr = out_ptr + cap
        p64 = in_ptr.to(tl.pointer_type(tl.uint64))
        idx0 = lane << 1
        idx1 = idx0 + 1
        v0, v1 = idx0 < n, idx1 < n
        tail = v0 & (~v1)
        # Issue paired 64-bit load and odd-tail load before waiting.
        w64 = tl.load(p64 + lane, mask=v1, other=0)
        odd_val = tl.load(in_ptr + idx0, mask=tail, other=0)
        raw0 = tl.where(tail, odd_val.to(tl.uint32), w64.to(tl.uint32))
        raw1 = (w64 >> 32).to(tl.uint32)
        rem0, rem1 = raw0 & cp_mask, raw1 & cp_mask
        end_p1 = (tl.cumsum(rem0 + rem1, 1) + bias.to(tl.uint32)) & cp_mask
        end_p0 = (end_p1 - rem1) & cp_mask
        qty0 = (raw0 >> csh) + (end_p0 < rem0).to(tl.uint32)
        qty1 = (raw1 >> csh) + (end_p1 < rem1).to(tl.uint32)
        ok = ((~v0) | (qty0 > 0)) & ((~v1) | (qty1 > 0))
        if tl.min(ok.to(tl.int32)) != 0:
            out_q64 = out_ptr.to(tl.pointer_type(tl.uint64))
            out_i64 = out_ids_ptr.to(tl.pointer_type(tl.uint64))
            q64 = qty0.to(tl.uint64) | (qty1.to(tl.uint64) << 32)
            i64 = idx0.to(tl.uint32).to(tl.uint64) | (
                idx1.to(tl.uint32).to(tl.uint64) << 32
            )
            tl.store(out_q64 + lane, q64, mask=v0)
            tl.store(out_i64 + lane, i64, mask=v0)
        else:
            k0 = (v0 & (qty0 > 0)).to(tl.int32)
            k1 = (v1 & (qty1 > 0)).to(tl.int32)
            pk = k0 + k1
            edst = tl.cumsum(pk, 1) - pk
            d0, d1 = edst, edst + k0
            tl.store(out_ptr + d0, qty0.to(tl.int32), mask=k0 != 0)
            tl.store(out_ptr + d1, qty1.to(tl.int32), mask=k1 != 0)
            tl.store(out_ids_ptr + d0, idx0, mask=k0 != 0)
            tl.store(out_ids_ptr + d1, idx1, mask=k1 != 0)

    @triton.jit(
        do_not_specialize=_DNS_V1,
        do_not_specialize_on_alignment=("in_ptr", "out_ptr"),
    )
    def _nsa_cp_round_robin_split_q_seqs_kernel_v1(
        in_ptr,
        out_ptr,
        n,
        cp_arg,
        bias,
        in_stride: tl.int64 = 1,
        MODE: tl.constexpr = 1,
    ):
        if MODE == 1:
            csh = cp_arg.to(tl.uint32)
            _pow2_single_wave_i32(
                in_ptr, out_ptr, n, (1 << csh) - 1, csh, bias
            )
        elif MODE == 2:
            csh = cp_arg.to(tl.uint32)
            _pow2_paired_wave_i32(
                in_ptr, out_ptr, n, (1 << csh) - 1, csh, bias
            )
        else:
            out_ty: tl.constexpr = in_ptr.dtype.element_ty
            elem_b: tl.constexpr = out_ty.primitive_bitwidth // 8
            ids_b = (n.to(tl.int64) * elem_b + 3) & ~3
            out_ids_ptr = (out_ptr.to(tl.pointer_type(tl.int8)) + ids_b).to(
                tl.pointer_type(tl.int32)
            )
            _nsa_cp_round_robin_split_q_seqs_kernel_v0(
                in_ptr, out_ptr, out_ids_ptr, n, in_stride, cp_arg, bias
            )

    _KERN_V1 = _nsa_cp_round_robin_split_q_seqs_kernel_v1[_GRID_1]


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


def nsa_cp_round_robin_split_q_seqs(
    extend_seqs_cpu, extend_seqs: torch.Tensor, cp_size=None, rank=None
) -> tuple[list[int], torch.Tensor, list[int], torch.Tensor]:
    """Return nonempty lengths and request IDs on the host and device."""
    _validate_extend_seqs(extend_seqs)
    cp_val, rank_val = _resolve_cp_config(cp_size, rank)
    bias = cp_val - 1 - rank_val
    host_lens, host_ids = _split_cpu(extend_seqs_cpu, cp_val, rank_val)
    if not extend_seqs.is_cuda:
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
    if _VERSION == "v1":
        if (
            extend_seqs.dtype is torch.int32
            and extend_seqs.is_contiguous()
            and (cp_val & (cp_val - 1)) == 0
        ):
            csh = cp_val.bit_length() - 1
            if n <= _WAVE_WIDTH:
                buf = extend_seqs.new_empty(2 * n)
                _KERN_V1(extend_seqs, buf, n, csh, bias, num_warps=1)
                return host_lens, buf[:kept], host_ids, buf[n : n + kept]
            if n <= _PAIR_WIDTH and (extend_seqs.data_ptr() & 7) == 0:
                cap = (n + 1) & ~1
                buf = extend_seqs.new_empty(2 * cap)
                _KERN_V1(extend_seqs, buf, n, csh, bias, 1, 2, num_warps=1)
                return host_lens, buf[:kept], host_ids, buf[cap : cap + kept]
            buf = extend_seqs.new_empty(2 * n)
            _KERN_V1(extend_seqs, buf, n, cp_val, bias, 1, 0, num_warps=1)
            return host_lens, buf[:kept], host_ids, buf[n : n + kept]
        stride = 1 if extend_seqs.is_contiguous() else extend_seqs.stride(0)
        out_lens, out_ids = _packed_output(extend_seqs, n)
        _KERN_V1(
            extend_seqs, out_lens, n, cp_val, bias, stride, 0, num_warps=1
        )
        return host_lens, out_lens[:kept], host_ids, out_ids[:kept]

    stride = 1 if extend_seqs.is_contiguous() else extend_seqs.stride(0)
    out_lens = extend_seqs.new_empty(n)
    out_ids = extend_seqs.new_empty(n, dtype=torch.int32)
    _nsa_cp_round_robin_split_q_seqs_kernel_v0[(1,)](
        extend_seqs,
        out_lens,
        out_ids,
        n,
        stride,
        cp_val,
        bias,
        num_warps=1,
    )
    return host_lens, out_lens[:kept], host_ids, out_ids[:kept]


__all__ = ["nsa_cp_round_robin_split_q_seqs"]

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

# SPDX-License-Identifier: Apache-2.0
import torch  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _copy_flat(
    D,
    S,
    OFF,
    SZ,
    N: tl.constexpr,
    W: tl.constexpr,
    FROM: tl.constexpr,
    WIDE: tl.constexpr,
    B: tl.constexpr,
):
    """Flat contiguous 1D copy: source rows form one contiguous element span
    and destination rows form another, so the whole copy reduces to a single
    flat masked load/store pair. Element addresses stay 32-bit whenever both
    tensors are small enough, which is the fast path on Ascend."""
    tile = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    if WIDE:
        tile = tile.to(tl.int64)
    i = tile * B + tl.arange(0, B)
    off = tl.load(OFF) * W
    size = tl.load(SZ) * W
    if FROM:
        source = i + off
        dest = i
    else:
        source = i
        dest = i + off
    valid = (i < N) & (i < size)
    value = tl.load(S + source, valid, other=0)
    tl.store(D + dest, value, valid)


@triton.jit
def _copy_strided(
    D,
    S,
    OFF,
    SZ,
    N: tl.constexpr,
    W: tl.constexpr,
    SH: tl.constexpr,
    DS: tl.constexpr,
    SS: tl.constexpr,
    FROM: tl.constexpr,
    WIDE: tl.constexpr,
    B: tl.constexpr,
):
    """Strided copy: source rows are contiguous in memory and destination
    rows are written out at strided row pitch (or vice versa). One flat masked
    load/store pair per tile; the in-row tail is walked back down the shape
    tuple to recover multi-axis coordinates."""
    tile = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    if WIDE:
        tile = tile.to(tl.int64)
    i = tile * B + tl.arange(0, B)
    offset = tl.load(OFF)
    size = tl.load(SZ)
    tail = i % W
    row = i // W
    if FROM:
        sr = row + offset
        dr = row
    else:
        sr = row
        dr = row + offset
    sa = sr * SS[0]
    da = dr * DS[0]
    for j in tl.static_range(len(SH) - 1, 0, -1):
        c = tail % SH[j]
        tail = tail // SH[j]
        sa += c * SS[j]
        da += c * DS[j]
    valid = (i < N) & (row < size)
    value = tl.load(S + sa, valid, other=0)
    tl.store(D + da, value, valid)


def _grid_for(t):
    """Grid covering every tile. The Ascend launcher rejects grid products
    above 65535 (coreDim), so a single 1D axis is used whenever it fits and a
    balanced 2D grid (both axes <= 32768) covers larger tile counts; the
    kernels fold the second axis back in with
    `program_id(0) + program_id(1) * num_programs(0)`."""
    if t <= 65535:
        return (t,)
    axis1 = triton.cdiv(t, 32768)
    axis0 = triton.cdiv(t, axis1)
    return (axis0, axis1)


def _frozen_fast(dst, src, dim, offset, sz, offset_src):
    assert dim == 0
    w = 1
    for size in dst.shape[1:]:
        w *= size
    n = min(dst.shape[0], src.shape[0]) * w
    if n:
        # Address-width guard: n and off*W both feed 32-bit address math in
        # the kernels, so switch to the 64-bit tile path before either can
        # exceed 2**31 (off is a runtime scalar, hence the pessimistic bound).
        wide = n * 2 >= 2**31 or w * max(src.shape[0], dst.shape[0]) >= 2**31
        if dst.is_contiguous() and src.is_contiguous():
            # Small copies are per-core-latency-bound (a 1-tile launch is 2x
            # slower than 8 tiles at [8,4096]); large copies want wide tiles
            # (B=32768 is ~13x faster than B=2048 at [16384,4096] and still
            # UB-safe for 1- and 2-byte dtypes). ~4M elements is the crossover.
            if n <= 1 << 22:
                b = max(4096, triton.next_power_of_2(triton.cdiv(n, 8)))
                b = min(b, 16384)
            else:
                b = 32768
            _copy_flat[_grid_for(triton.cdiv(n, b))](
                dst,
                src,
                offset,
                sz,
                n,
                w,
                offset_src,
                wide,
                b,
                num_warps=4,
                num_stages=1,
            )
            return dst
        b = 1024
        _copy_strided[_grid_for(triton.cdiv(n, b))](
            dst,
            src,
            offset,
            sz,
            n,
            w,
            tuple(dst.shape),
            tuple(dst.stride()),
            tuple(src.stride()),
            offset_src,
            wide,
            b,
            num_warps=4,
            num_stages=1,
        )
    return dst


@triton.jit
def _alias_strided(
    D,
    S,
    O,
    OFF,
    SZ,
    N: tl.constexpr,
    W: tl.constexpr,
    SH: tl.constexpr,
    DS: tl.constexpr,
    SS: tl.constexpr,
    OS: tl.constexpr,
    FROM_SRC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Shared-storage copy: dst and src view the same underlying storage, so
    the result must be materialized into a fresh buffer to avoid a read-after-
    overwrite hazard. For every element we keep the original value when the
    row is outside the copied span and take the new value when it is inside."""
    i = (
        tl.cast(tl.program_id(0), tl.int64)
        + tl.cast(tl.program_id(1), tl.int64) * tl.num_programs(0)
    ) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row = i // W
    tail = i % W
    off = tl.load(OFF).to(tl.int64)
    size = tl.load(SZ).to(tl.int64)
    if FROM_SRC:
        take = row < size
        sr = row + off
    else:
        take = (row >= off) & (row < off + size)
        sr = row - off
    da = row * DS[0]
    sa = sr * SS[0]
    oa = row * OS[0]
    for axis in tl.static_range(len(SH) - 1, 0, -1):
        coord = tail % SH[axis]
        tail = tail // SH[axis]
        da += coord * DS[axis]
        sa += coord * SS[axis]
        oa += coord * OS[axis]
    old = tl.load(D + da, (i < N) & ~take, other=0)
    new = tl.load(S + sa, (i < N) & take, other=0)
    tl.store(O + oa, tl.where(take, new, old), i < N)


def _shared_storage_copy(dst, src, offset, sz, offset_src):
    out = torch.empty(tuple(dst.shape), device=dst.device, dtype=dst.dtype)
    width = 1
    for size in dst.shape[1:]:
        width *= size
    if dst.numel():
        tiles = triton.cdiv(dst.numel(), 256)
        _alias_strided[_grid_for(tiles)](
            dst,
            src,
            out,
            offset,
            sz,
            dst.numel(),
            max(width, 1),
            tuple(dst.shape),
            tuple(dst.stride()),
            tuple(src.stride()),
            tuple(out.stride()),
            offset_src,
            256,
            num_warps=4,
        )
    return out


def memcpy_triton(dst, src, dim, offset, sz, offset_src):
    assert dim == 0
    if (
        dst.numel()
        and src.numel()
        and dst.untyped_storage().data_ptr()
        == src.untyped_storage().data_ptr()
    ):
        return _shared_storage_copy(dst, src, offset, sz, offset_src)
    return _frozen_fast(dst, src, dim, offset, sz, offset_src)


__all__ = ["memcpy_triton"]

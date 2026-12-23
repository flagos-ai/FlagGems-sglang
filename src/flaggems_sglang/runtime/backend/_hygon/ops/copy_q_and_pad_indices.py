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

"""Copy noncontiguous queries and right-pad index rows with -1."""

from __future__ import annotations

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

# Keep pointer alignment and input dimensions out of the specialization key.
_DNS = (
    "Q",
    "O",
    "I",
    "J",
    "N",
    "H",
    "D",
    "K",
    "P",
    "s0",
    "s1",
    "stride",
    "q_blocks",
    "swap",
)
_MAX_GRID_Y = 65535  # Swap grid axes for larger row counts.

_SMALL_INDEX_BYTES: dict[int, int] = {}


def _small_index_bytes(device: torch.device) -> int:
    idx = torch.cuda.current_device() if device.index is None else device.index
    if idx not in _SMALL_INDEX_BYTES:
        props = torch.cuda.get_device_properties(idx)
        l2 = int(getattr(props, "L2_cache_size", 0) or 0)
        _SMALL_INDEX_BYTES[idx] = (l2 if l2 > 0 else 8 * 1024 * 1024) // 8
    return _SMALL_INDEX_BYTES[idx]


def _is_q_aligned(q, out, d, s0, s1) -> bool:
    """Check that each BF16 row starts on a 16-byte boundary."""
    return ((q.data_ptr() | out.data_ptr()) & 15) == 0 and (
        (d | s0 | s1) & 7
    ) == 0


def can_copy_q_and_pad_indices(
    q: torch.Tensor,
    indices: torch.Tensor,
    padded_width: int,
) -> bool:
    return bool(
        q.is_cuda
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


@triton.jit
def _copy_indices_tile(indices, padded, k, p, stride, row, start, lanes):
    width: tl.constexpr = lanes.shape[0]
    src = indices + row * stride + start
    dst = padded + row * p + start
    if start + width <= k:
        values = tl.load(src + lanes)
    elif start < k:
        values = tl.load(src + lanes, mask=lanes < k - start, other=-1)
    else:
        values = tl.full((width,), -1, tl.int32)
    tl.store(dst + lanes, values, mask=lanes < p - start)


@triton.jit(do_not_specialize=_DNS, do_not_specialize_on_alignment=_DNS)
def _copy_q_and_pad_indices_kernel_v0(
    Q,
    O,
    I,
    J,
    N: tl.uint32,
    H: tl.uint32,
    D: tl.int64,
    K: tl.int64,
    P: tl.int64,
    s0: tl.int64,
    s1: tl.int64,
    stride: tl.int64,
    q_blocks: tl.uint32,
    swap: tl.uint32,
    MODE: tl.constexpr,
    BD: tl.constexpr,
):
    # Modes 0, 1 and 2 handle padding only, aligned copies and general copies.
    if MODE == 0:
        p0, p1 = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        row = tl.where(swap != 0, p0, p1)
        start = tl.where(swap != 0, p1, p0) * BD
        lanes = tl.arange(0, BD)
        _copy_indices_tile(I, J, K, P, stride, row, start, lanes)
        return

    pid = tl.program_id(0).to(tl.uint32)
    h64 = H.to(tl.int64)
    if pid < q_blocks:
        if MODE == 1:
            d_tiles = ((D + BD - 1) // BD).to(tl.uint32)
            group = pid // d_tiles
            start = (pid % d_tiles).to(tl.int64) * BD
            cols = tl.arange(0, BD)
            # Aligned rows let one predicate guard eight adjacent elements.
            col_ok = ((cols // 8) < ((D - start) // 8))[None, :]
            if BD == 512:
                h_grps = (H - 1) // 2 + 1
                parts = tl.arange(0, 8)
                heads = (group % h_grps).to(tl.int64) * 2 + parts % 2
                rows = (group // h_grps).to(tl.int64) * 4 + parts // 2
                src = tl.multiple_of(Q + rows * s0 + heads * s1 + start, 8)
                dst = tl.multiple_of(O + (rows * h64 + heads) * D + start, 8)
                valid = ((rows < N) & (heads < H))[:, None] & col_ok
            else:
                head = (group % H).to(tl.int64)
                rows = (group // H).to(tl.int64) * 4 + tl.arange(0, 4)
                src = tl.multiple_of(Q + rows * s0 + head * s1 + start, 8)
                dst = tl.multiple_of(O + (rows * h64 + head) * D + start, 8)
                valid = (rows < N)[:, None] & col_ok
            qv = tl.load(
                src[:, None] + cols[None, :],
                valid,
                other=0,
                cache_modifier=".cg",
            )
            tl.store(
                dst[:, None] + cols[None, :], qv, valid, cache_modifier=".cs"
            )
        else:
            d_tiles = ((D + 1023) >> 10).to(tl.uint32)
            group = pid // d_tiles
            start = (pid % d_tiles).to(tl.int64) * 1024
            lq = tl.arange(0, 1024)
            rq, hq = (group % N).to(tl.int64), (group // N).to(tl.int64)
            vq = lq < D - start
            qv = tl.load(Q + rq * s0 + hq * s1 + start + lq, vq, other=0)
            tl.store(O + (rq * h64 + hq) * D + start + lq, qv, vq)
        return

    i_tiles = ((P + 1023) >> 10).to(tl.uint32)
    blk = pid - q_blocks
    row, start = (blk // i_tiles).to(tl.int64), (blk % i_tiles).to(
        tl.int64
    ) * 1024
    lanes = tl.arange(0, 1024)
    _copy_indices_tile(I, J, K, P, stride, row, start, lanes)


if _VERSION == "v1":
    import triton.experimental.tle.language as _tle

    @triton.jit(do_not_specialize=_DNS, do_not_specialize_on_alignment=_DNS)
    def _copy_q_and_pad_indices_kernel_v1(
        Q,
        O,
        I,
        J,
        N: tl.uint32,
        H: tl.uint32,
        D: tl.int64,
        K: tl.int64,
        P: tl.int64,
        s0: tl.int64,
        s1: tl.int64,
        stride: tl.int64,
        q_blocks: tl.uint32,
        swap: tl.uint32,
        MODE: tl.constexpr,
        BD: tl.constexpr,
        NW: tl.constexpr,
    ):
        if MODE == 0:
            p0, p1 = tl.program_id(0).to(tl.int64), tl.program_id(1).to(
                tl.int64
            )
            row = tl.where(swap != 0, p0, p1)
            start = tl.where(swap != 0, p1, p0) * BD
            lanes = _tle.gpu.set_layout(
                tl.arange(0, BD),
                _tle.gpu.BlockEncoding([1], [64], [NW], [0]),
            )
            _copy_indices_tile(I, J, K, P, stride, row, start, lanes)
            return

        pid = tl.program_id(0).to(tl.uint32)
        h64 = H.to(tl.int64)
        if pid < q_blocks:
            if MODE == 1:
                d_tiles = ((D + BD - 1) // BD).to(tl.uint32)
                group = pid // d_tiles
                start = (pid % d_tiles).to(tl.int64) * BD
                head = (group % H).to(tl.int64)
                rows = (group // H).to(tl.int64) * 4 + tl.arange(0, 4)
                cols = tl.arange(0, BD)
                sb = tl.multiple_of(Q + rows * s0 + head * s1 + start, 8)
                db = tl.multiple_of(O + (rows * h64 + head) * D + start, 8)
                src = _tle.gpu.set_layout(
                    sb[:, None] + cols[None, :],
                    _tle.gpu.BlockEncoding([1, 8], [1, 64], [4, 1], [1, 0]),
                )
                dst = _tle.gpu.set_layout(
                    db[:, None] + cols[None, :],
                    _tle.gpu.BlockEncoding([1, 8], [1, 64], [4, 1], [1, 0]),
                )
                m = _tle.gpu.set_layout(
                    (rows < N)[:, None]
                    & ((cols // 8) < ((D - start) // 8))[None, :],
                    _tle.gpu.BlockEncoding([1, 8], [1, 64], [4, 1], [1, 0]),
                )
                qv = tl.load(src, mask=m, other=0, cache_modifier=".cg")
                tl.store(dst, qv, mask=m, cache_modifier=".cs")
            else:
                d_tiles = ((D + 1023) >> 10).to(tl.uint32)
                group = pid // d_tiles
                start = (pid % d_tiles).to(tl.int64) * 1024
                lq = _tle.gpu.set_layout(
                    tl.arange(0, 1024),
                    _tle.gpu.BlockEncoding([1], [64], [4], [0]),
                )
                rq, hq = (group % N).to(tl.int64), (group // N).to(tl.int64)
                vq = lq < D - start
                qv = tl.load(Q + rq * s0 + hq * s1 + start + lq, vq, other=0)
                tl.store(O + (rq * h64 + hq) * D + start + lq, qv, vq)
            return

        i_tiles = ((P + 1023) >> 10).to(tl.uint32)
        blk = pid - q_blocks
        row, start = (blk // i_tiles).to(tl.int64), (blk % i_tiles).to(
            tl.int64
        ) * 1024
        lanes = _tle.gpu.set_layout(
            tl.arange(0, 1024),
            _tle.gpu.BlockEncoding([1], [64], [4], [0]),
        )
        _copy_indices_tile(I, J, K, P, stride, row, start, lanes)


def _launch_config(q, out, indices, padded, *, use_tle):
    """Select the grid and tile sizes for the input layout."""
    n, h, d = q.shape
    k, p = indices.shape[1], padded.shape[1]
    swap = q_blocks = 0
    if out is q:
        # Only indices need work. Large batches exceed the grid Y limit.
        mode = 0
        s0 = s1 = 0
        size = n * p * 4  # INT32 output bytes.
        small = _small_index_bytes(q.device)
        block, warps = (512, 2) if size < small else (1024, 4)
        tiles = triton.cdiv(p, block)
        swap = int(n > _MAX_GRID_Y)
        grid = (n, tiles) if swap else (tiles, n)
    else:
        s0, s1 = q.stride()[:2]
        warps = 4
        if _is_q_aligned(q, out, d, s0, s1):
            mode = 1
            block = 512 if d <= 512 else 1024
            heads = triton.cdiv(h, 2) if not use_tle and block == 512 else h
            q_blocks = triton.cdiv(n, 4) * heads * triton.cdiv(d, block)
        else:
            mode = 2
            block = 1024
            q_blocks = n * h * triton.cdiv(d, block)
        grid = (q_blocks + n * triton.cdiv(p, 1024),)

    args = (
        q,
        out,
        indices,
        padded,
        n,
        h,
        d,
        k,
        p,
        s0,
        s1,
        indices.stride(0),
        q_blocks,
        swap,
    )
    options = dict(MODE=mode, BD=block, num_warps=warps)
    if mode == 1:
        options["waves_per_eu"] = 4
    if use_tle:
        options["NW"] = warps
    return grid, args, options


def _launch_v0(q, out, indices, padded):
    grid, args, options = _launch_config(
        q, out, indices, padded, use_tle=False
    )
    _copy_q_and_pad_indices_kernel_v0[grid](*args, **options)


def _launch_v1(q, out, indices, padded):
    grid, args, options = _launch_config(q, out, indices, padded, use_tle=True)
    _copy_q_and_pad_indices_kernel_v1[grid](*args, **options)


def copy_q_and_pad_indices(
    q: torch.Tensor,
    indices: torch.Tensor,
    padded_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse contiguous queries and return a new padded index tensor."""
    if not can_copy_q_and_pad_indices(q, indices, padded_width):
        raise ValueError(
            "unsupported Q/indices layout for fused decode-input copy"
        )
    n = q.shape[0]
    q_out = q if q.is_contiguous() else q.new_empty(q.shape)
    padded = indices.new_empty((n, padded_width))
    if n:
        launch = _launch_v1 if _VERSION == "v1" else _launch_v0
        launch(q, q_out, indices, padded)
    return q_out, padded

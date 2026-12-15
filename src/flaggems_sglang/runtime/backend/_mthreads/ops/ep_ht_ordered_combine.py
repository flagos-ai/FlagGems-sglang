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
"""Combine ragged expert-parallel return packets in physical peer order."""

import torch
import triton
import triton.language as tl

__all__ = ["ep_ht_ordered_combine"]


@triton.jit(do_not_specialize=["rows", "capacity", "hidden"])
def _combine_peer_partials(
    partials,
    slots,
    out,
    rows,
    capacity,
    hidden,
    PEERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    peer_capacity = capacity.to(tl.int64)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for peer in tl.static_range(PEERS):
        slot = tl.load(slots + peer * rows + row).to(tl.int64)
        part = tl.load(
            partials + (peer * peer_capacity + slot) * hidden + col,
            (slot >= 0) & (slot < capacity) & (col < hidden),
            other=0.0,
        )
        acc = acc + part.to(tl.float32)
    tl.store(out + row * hidden + col, acc, col < hidden)


def ep_ht_ordered_combine(
    peer_partials: torch.Tensor,
    slots: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather BF16 peer partials, sum in FP32 and round to BF16 once.

    `peer_partials` is contiguous [peers, capacity, hidden]. `slots` is
    contiguous int32 [peers, output_rows]. Each slot is local to its peer;
    slots outside [0, capacity) represent absent contributions. Inputs are
    read-only and must reside on the same device. Transport and the lifetime
    of its receive buffers are managed by the caller. For MUSA Graph capture,
    pass a caller-owned contiguous BF16 `out` of shape [output_rows, hidden];
    it must not share storage with either input.
    """
    if peer_partials.ndim != 3 or slots.ndim != 2:
        raise ValueError("expected [peers, capacity, hidden] and [peers, rows]")
    peers, capacity, hidden = peer_partials.shape
    if slots.shape[0] != peers:
        raise ValueError("peer dimension must match")
    if peer_partials.dtype != torch.bfloat16 or slots.dtype != torch.int32:
        raise TypeError("expected BF16 peer partials and int32 slots")
    if peer_partials.device != slots.device:
        raise ValueError("peer partials and slots must be on the same device")
    if not peer_partials.is_contiguous() or not slots.is_contiguous():
        raise ValueError("peer partials and slots must be contiguous")

    rows = slots.shape[1]
    if out is None:
        out = peer_partials.new_empty((rows, hidden))
    else:
        if (
            out.shape != (rows, hidden)
            or out.dtype != peer_partials.dtype
            or out.device != peer_partials.device
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous BF16 [rows, hidden] on the input device")
        if out.numel() and (
            torch._C._overlaps(out, peer_partials) or torch._C._overlaps(out, slots)
        ):
            raise ValueError("out must not share storage with either input")
    if not rows or not hidden:
        return out
    if not peers or not capacity:
        return out.zero_()

    block = 512
    with torch.musa.device(peer_partials.device):
        _combine_peer_partials[(rows, triton.cdiv(hidden, block))](
            peer_partials,
            slots,
            out,
            rows,
            capacity,
            hidden,
            peers,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out

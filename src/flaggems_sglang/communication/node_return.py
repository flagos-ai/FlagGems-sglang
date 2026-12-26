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

"""Stable row expansion and node-local expert return for MUSA DeepEP Normal."""

import torch
import triton
import triton.language as tl

_PEERS = 8
# A CTA scans up to 512 source rows for one destination, including the tail.
_MAX_SOURCE_ROWS = 512


@triton.jit(do_not_specialize=["rows", "row_stride", "peer_stride"])
def _expand(
    mask,
    starts,
    packed,
    inverse,
    rows,
    row_stride,
    peer_stride,
    BLOCK: tl.constexpr,
):
    peer = tl.program_id(0)
    row = tl.arange(0, BLOCK)
    active = tl.load(
        mask + row * row_stride + peer * peer_stride,
        mask=row < rows,
        other=False,
    )
    first = tl.load(starts + peer)
    offset = first + tl.cumsum(active.to(tl.int32), 0) - 1
    tl.store(packed + offset, row.to(tl.int64), mask=active)
    tl.store(
        inverse + peer * rows + row,
        tl.where(active, offset, -1),
        mask=row < rows,
    )


@triton.jit(do_not_specialize=["rows"])
def _subtotal(
    returned, inverse, output, rows, HIDDEN: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for peer in tl.static_range(8):
        index = tl.load(inverse + peer * rows + row)
        value = tl.load(
            returned + index * HIDDEN + col,
            mask=(index >= 0) & (col < HIDDEN),
            other=0,
        ).to(tl.float32)
        acc = tl.where(index >= 0, acc + value, acc)
    # The existing subtotal starts with positive zero. Preserve its bits when
    # lowering elides a first addition of zero and the BF16 operand is -0.
    bits = acc.to(tl.int32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    tl.store(
        output + row * HIDDEN + col,
        bits.to(tl.float32, bitcast=True),
        mask=col < HIDDEN,
    )


def supports_node_return(mask):
    """Whether one scan CTA per destination covers this source packet."""
    return (
        mask.device.type == "musa"
        and mask.dtype == torch.bool
        and mask.ndim == 2
        and mask.size(1) == _PEERS
        and mask.size(0) <= _MAX_SOURCE_ROWS
    )


def plan_node_return(mask):
    """Build rank-major all-to-all splits, source rows and the inverse return map.

    A source row occurs at most once per destination. Its order within that
    destination is retained. The host counts also serve the MCCL split API.
    """
    if not supports_node_return(mask):
        raise ValueError("unsupported MUSA node dispatch mask")
    counts = mask.sum(dim=0, dtype=torch.int32)
    splits = counts.tolist()
    rows = mask.size(0)
    packed = torch.empty(sum(splits), dtype=torch.int64, device=mask.device)
    inverse = torch.empty(
        (_PEERS, rows), dtype=torch.int32, device=mask.device
    )
    if rows:
        starts = counts.cumsum(0, dtype=torch.int32) - counts
        _expand[(_PEERS,)](
            mask,
            starts,
            packed,
            inverse,
            rows,
            mask.stride(0),
            mask.stride(1),
            _MAX_SOURCE_ROWS,
            num_warps=4,
        )
    return splits, packed, inverse


def fold_node_return(returned, inverse):
    """Sum BF16 contributions in node-local rank order, leaving the subtotal FP32.

    The consumer performs the original cross-node addition and BF16 conversion.
    The inverse is the map built by plan_node_return for this dispatch.
    """
    if (
        returned.device.type != "musa"
        or returned.dtype != torch.bfloat16
        or returned.ndim != 2
        or not returned.is_contiguous()
        or inverse.device != returned.device
        or inverse.dtype != torch.int32
        or inverse.ndim != 2
        or inverse.size(0) != _PEERS
        or not inverse.is_contiguous()
    ):
        raise ValueError("incompatible expert return buffer or inverse map")
    rows, hidden = inverse.size(1), returned.size(1)
    output = torch.empty(
        (rows, hidden), dtype=torch.float32, device=returned.device
    )
    if rows and hidden:
        _subtotal[(rows, triton.cdiv(hidden, 512))](
            returned,
            inverse,
            output,
            rows,
            hidden,
            512,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output

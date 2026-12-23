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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import triton
import triton.language as tl


@triton.jit
def _pre_reorder_scatter_kernel(
    input_ptr,  # [num_tokens, hidden] token rows to broadcast
    out_ptr,  # [n, hidden] gateup_input, written in place
    dst_ptr,  # [num_tokens, topk] int32 permutation of [0, n)
    ids_ptr,  # [num_tokens, topk] int32 expert ids
    scale_ptr,  # [1] fp32 (unused when HAS_SCALE is False)
    HAS_SCALE: tl.constexpr,
    HIDDEN: tl.constexpr,  # hidden_size as compile-time constant
    NLE: tl.constexpr,  # num_local_experts as compile-time constant
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,  # column-tile width for the row scan
):
    """One CTA per (topk slot, token) writes exactly one output row with a
    contiguous row scan. Keeping every store a contiguous BLOCK-wide span is
    what makes this fast on Ascend: scatter formulations that build a 2D
    (slots x columns) pointer tensor defeat the vectorized store path and run
    several orders of magnitude slower.

    grid = (TOPK, num_tokens). Slot on the minor axis keeps the TOPK CTAs of
    one token adjacent, so their index loads and the token row read hit L2.
    """
    slot = tl.program_id(0)
    t = tl.program_id(1)

    eid = tl.load(ids_ptr + t * TOPK + slot)
    if eid != NLE:
        dst = tl.load(dst_ptr + t * TOPK + slot)
        s = 1.0
        if HAS_SCALE:
            s = 1.0 / tl.load(scale_ptr)
        for start in range(0, HIDDEN, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < HIDDEN
            x = tl.load(input_ptr + t * HIDDEN + cols, mask=mask, other=0.0)
            x = x.to(tl.float32) * s
            x = x.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + dst * HIDDEN + cols, x, mask=mask)


def pre_reorder_cutlass(
    input,
    gateup_input,
    src2dst,
    topk_ids,
    a1_scales,
    num_local_experts,
    topk,
    num_tokens,
    hidden_size,
):
    out = gateup_input
    if topk_ids.numel() == 0:
        return out

    # The kernel indexes with flat row-major offsets; make that assumption
    # explicit (host-side, free for the already-contiguous benchmark cases).
    if not input.is_contiguous():
        input = input.contiguous()
    if not out.is_contiguous():
        out = out.contiguous()
    if not src2dst.is_contiguous():
        src2dst = src2dst.contiguous()
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()

    grid = (topk, num_tokens)
    _pre_reorder_scatter_kernel[grid](
        input,
        out,
        src2dst,
        topk_ids,
        a1_scales if a1_scales is not None else input,
        HAS_SCALE=a1_scales is not None,
        HIDDEN=hidden_size,
        NLE=num_local_experts,
        TOPK=topk,
        BLOCK=2048,
        num_warps=4,
    )
    return out


__all__ = ["pre_reorder_cutlass"]

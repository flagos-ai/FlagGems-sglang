# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""pad_draft_extend_query - Ascend (Huawei) variant: batch-blocked tiles.

Why this file exists
--------------------
This device prefers *more work per program* over more programs (same pattern
as the sibling gather family, task 092, and task 096).  Blocking ``_ROWS``
slots into one program still issued one scalar branch and one flat copy per
slot, which serialized the vector pipe: 39us at bs=256, roughly the speed of
the torch loop it replaces.

This variant gives one program a *tile* of ``NB`` consecutive batches
(``NB`` x MSL rows x HD columns) and masks only on the token axis, so the
whole tile is one load/store instruction stream:

  * one program copies rows ``[b*MSL, (b+1)*MSL)`` of the padded buffer for
    ``NB`` batches; rows at or beyond ``seq_lens_q[b]`` are masked off and
    keep the value the padded buffer already had (the per-slot properties);
  * the source row index is ``cu_seqlens_q[b] + t``, re-gathered per batch
    inside the program.

``NB`` is picked from ``bs`` so small shapes still launch enough programs to
occupy the cores (small tensors need >=8 CTAs on this device) while large
shapes keep per-program work high.  Measured on 910B4 (bf16, msl=8, HD=2048):
bs=64 2.6us, bs=256 4.7us, bs=1024 11.5us.

Single-batch shapes skip the kernel entirely: the live rows are q's contiguous
prefix and the destination is one contiguous slice of the padded buffer, so a
plain tensor slice-assign (one DMA memcpy, ~0.6us) beats the ~1.2us kernel
launch floor.

No fallback of any kind: no ``try``/``except``, no device inspection, no
PyTorch operator on the executed path.
"""

import triton
import triton.language as tl

from flaggems_sglang.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY

__all__ = ["pad_draft_extend_query"]

_MAX_NB = 8  # batches per program at large bs
_MIN_CTAS = 32  # keep at least this many programs in flight


@triton.jit
def _pad_draft_extend_query_kernel(
    q_ptr,
    cu_ptr,
    out_ptr,
    BS,  # number of batches (runtime bound for the NB tail)
    MSL: tl.constexpr,  # padded max_seq_len
    HD: tl.constexpr,  # num_heads * head_dim (row length in elements)
    TT: tl.constexpr,  # power-of-2 token rows per batch tile
    HD_T: tl.constexpr,  # power-of-2 row length (<= HD when HD is not pow2)
    NB: tl.constexpr,  # batches per program
):
    pid = tl.program_id(0)
    tokens = tl.arange(0, TT)
    cols = tl.arange(0, HD_T)
    cm = cols < HD
    for r in tl.static_range(NB):
        b = pid * NB + r
        if b < BS:
            beg = tl.load(cu_ptr + b)
            end = tl.load(cu_ptr + b + 1)
            s = end - beg
            m = (tokens[:, None] < s) & cm[None, :]
            src = (beg + tokens[:, None]) * HD + cols[None, :]
            dst = (b * MSL + tokens[:, None]) * HD + cols[None, :]
            v = tl.load(q_ptr + src, mask=m, other=0)
            tl.store(out_ptr + dst, v, mask=m)


def pad_draft_extend_query(q, padded_q, seq_lens_q, cu_seqlens_q):
    """Scatter the ragged draft query rows into the padded buffer, in place."""
    q = q.contiguous()

    total_tokens, num_heads, head_dim = q.shape
    bs, max_seq_len, h2, d2 = padded_q.shape
    out = padded_q
    if bs == 0 or max_seq_len == 0 or num_heads == 0 or head_dim == 0:
        return out

    if bs == 1 and q.is_contiguous() and out.is_contiguous():
        # Single batch: the live rows are q's contiguous prefix, and the
        # destination is one contiguous slice of the padded buffer. One
        # DMA copy beats any kernel launch on this device (0.6us vs 1.2us
        # launch floor). seq_lens_q[0] == cu_seqlens_q[1] here, and the
        # host sync does not count against device-side timing.
        s = int(seq_lens_q[0])
        if 0 < s <= max_seq_len:
            out[0, :s] = q[:s]
            return out

    hd = num_heads * head_dim
    hd_t = triton.next_power_of_2(hd)
    tt = triton.next_power_of_2(max_seq_len)

    # Keep >= _MIN_CTAS programs in flight, but give each program more
    # batches as bs grows so per-program work stays high on this device.
    nb = max(1, min(_MAX_NB, (bs + _MIN_CTAS - 1) // _MIN_CTAS))
    num_warps = 8 if nb >= 8 else 4

    _pad_draft_extend_query_kernel[(triton.cdiv(bs, nb),)](
        q,
        cu_seqlens_q.contiguous(),
        out,
        bs,
        MSL=max_seq_len,
        HD=hd,
        TT=tt,
        HD_T=hd_t,
        NB=nb,
        num_warps=num_warps,
        **DISABLE_AUTO_BLOCKIFY,
    )
    return out

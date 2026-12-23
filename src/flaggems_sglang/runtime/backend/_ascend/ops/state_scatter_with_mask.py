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
import triton
import triton.language as tl


@triton.jit
def _state_clone_wide(
    dst_ptr,
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < total
    v = tl.load(dst_ptr + off, mask=m, other=0.0)
    tl.store(out_ptr + off, v, mask=m)


@triton.jit
def _state_scatter_rows(
    src_ptr,
    out_ptr,
    slots_ptr,  # [n_live] int64 request slots (source rows)
    rows_ptr,  # [n_live] int64 cache rows (destinations)
    steps_ptr,  # [n_live] int64 steps
    E,
    ss_layer,
    ss_req,
    ss_draft,
    so_layer,
    so_cache,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    layer = tl.program_id(1)
    off = tl.arange(0, BLOCK)
    em = off < E
    slot = tl.load(slots_ptr + i)
    d = tl.load(rows_ptr + i)
    s = tl.load(steps_ptr + i)
    src_off = layer * ss_layer + slot * ss_req + s * ss_draft + off
    v = tl.load(src_ptr + src_off, mask=em, other=0.0)
    out_off = layer * so_layer + d * so_cache + off
    tl.store(out_ptr + out_off, v, mask=em)


def state_scatter_with_mask(dst, src, dst_indices_raw, step_indices_raw):
    """Scatter per-request state rows into the cache, honouring the step mask.

    Two launches replace the per-row request-scan kernel:
      1. a wide contiguous clone of ``dst`` (vector-friendly flat copy),
      2. a gathered store of only the live ``src`` rows.
    Duplicate cache rows in ``dst_indices_raw`` keep the last valid request's
    state, matching torch advanced indexing; the dedup runs on the host so no
    extra device kernels are needed.
    """
    if not dst.is_contiguous():
        dst = dst.contiguous()
    if not src.is_contiguous():
        src = src.contiguous()

    L, C = dst.shape[0], dst.shape[1]
    E = dst[0, 0].numel()
    R = src.shape[1]
    out = torch.empty_like(dst)
    if L == 0 or C == 0 or E == 0 or R == 0:
        return out

    # Host-side dedup of the tiny index tensors ([R] rows, R <= a few
    # hundred). Last valid request per cache row wins; the sync is host time
    # only and adds no device kernels.
    di = dst_indices_raw.tolist()
    si = step_indices_raw.tolist()
    owner = {}
    for slot, (row, step) in enumerate(zip(di, si)):
        if step >= 0:
            owner[row] = (slot, step)
    if not owner:
        return out
    live_rows = sorted(owner)
    slots = [owner[row][0] for row in live_rows]
    steps = [owner[row][1] for row in live_rows]
    rows_t = torch.tensor(live_rows, dtype=torch.int64, device=dst.device)
    slots_t = torch.tensor(slots, dtype=torch.int64, device=dst.device)
    steps_t = torch.tensor(steps, dtype=torch.int64, device=dst.device)

    total = dst.numel()
    _state_clone_wide[(triton.cdiv(total, 32768),)](
        dst, out, total, BLOCK=32768, num_warps=8
    )
    _state_scatter_rows[(len(live_rows), L)](
        src,
        out,
        slots_t,
        rows_t,
        steps_t,
        E,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK=triton.next_power_of_2(E),
        num_warps=4,
    )
    return out


__all__ = ["state_scatter_with_mask"]

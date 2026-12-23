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

"""fused_moe_dispatch_index for CDNA3 (gfx942).

The generic sort path (more than 4096 ids) launches its kernel with 2 warps,
128 threads on wave64, while the per-expert vectors of the vector
``tl.atomic_add`` that claims each chunk's rank cursors are only EPOW2 wide
(64 for 32 experts). Their elements then have copies in several threads. One
copy performs the atomic, so the per-expert counts in ``masked_m`` stay right,
but the old value it returns exists only in that thread. When the kernel
reads the cursors back through ``tl.gather``, copies in other waves go
through shared memory and can hand back another copy's value, so ranks repeat
and ``src2dst`` holds duplicate slots for up to 63 experts.

Here every cursor lives in a single thread: EPOW2 is at least 64 and the
launch keeps ``num_warps * 64 <= EPOW2`` (one warp up to 63 experts, two up to
127, four from 128 on). The extra histogram bins stay empty and the atomic
still masks the bins past the expert count. From 128 experts on, four warps
with 256-wide chunks are also 1.35-3.4x faster than the generic two-warp
launch from 32K ids up (0.98-1.14x at 4K-8K ids). The scan path (4096 ids or
fewer) has no atomics and is unchanged.
"""

import torch
import triton

from flaggems_sglang.ops.fused_moe_dispatch_index import (
    _RANK_SORT_MIN,
    _moe_dispatch_sort_kernel,
)
from flaggems_sglang.ops.fused_moe_dispatch_index import (
    fused_moe_dispatch_index as _generic,
)


def fused_moe_dispatch_index(topk_ids, num_local_experts, m_max):
    n_elements = topk_ids.numel()
    if n_elements <= _RANK_SORT_MIN:
        return _generic(topk_ids, num_local_experts, m_max)

    epow2 = max(64, 1 << num_local_experts.bit_length())
    warps = min(4, epow2 // 64)
    block = 128 if warps < 4 and n_elements * warps <= 65536 else 256
    masked_m = torch.zeros(
        (num_local_experts,), dtype=torch.int32, device=topk_ids.device
    )
    dst = torch.empty((n_elements,), dtype=torch.int32, device=topk_ids.device)
    _moe_dispatch_sort_kernel[(triton.cdiv(n_elements, block),)](
        topk_ids,
        masked_m,
        dst,
        n_elements,
        topk_ids.shape[1],
        topk_ids.stride(0),
        topk_ids.stride(1),
        m_max,
        BLOCK=block,
        E=num_local_experts,
        EPOW2=epow2,
        num_warps=warps,
        num_stages=1,
    )
    return masked_m, dst


__all__ = ["fused_moe_dispatch_index"]

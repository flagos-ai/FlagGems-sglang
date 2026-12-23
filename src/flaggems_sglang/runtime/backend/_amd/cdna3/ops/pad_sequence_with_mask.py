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

"""pad_sequence_with_mask for CDNA3 (gfx942).

On HIP the generic op runs its tile kernel with 32 warps when the padded
output holds 16M to 2^25 elements. On 64-lane waves that is 2048 threads per
program, over the 1024-thread workgroup limit, and the launch fails. In that
range this version launches the same kernel with the generic tiles and 16
warps, the most a workgroup takes; every other size calls the generic op.
With those 128-column tiles, max_len past 8192 (hidden > 64) still exceeds
Triton's 2^20-element tensor limit and fails, as it does in the generic op.
"""

import torch
import triton

from flaggems_sglang.ops.pad_sequence_with_mask import _compact
from flaggems_sglang.ops.pad_sequence_with_mask import (
    pad_sequence_with_mask as _generic,
)


def pad_sequence_with_mask(input_emb, offsets, lengths, max_len):
    b = offsets.shape[0]
    hidden = input_emb.shape[1]
    n = b * max_len * hidden
    if not 16000000 <= n < 33554432:
        return _generic(input_emb, offsets, lengths, max_len)
    output = input_emb.new_empty((b, max_len, hidden))
    attn_mask = input_emb.new_empty((b * max_len,), dtype=torch.bool)
    bh = min(triton.next_power_of_2(hidden), 128)
    nh = triton.cdiv(hidden, bh)
    np = min(b * nh, 65535)
    _compact.run(
        input_emb,
        offsets,
        lengths,
        output,
        attn_mask,
        (
            b,
            max_len,
            hidden,
            input_emb.shape[0],
            input_emb.stride(0),
            input_emb.stride(1),
            offsets.stride(0),
            lengths.stride(0),
            triton.next_power_of_2(max_len),
            bh,
            nh,
            np,
        ),
        ".cg" if input_emb.numel() >= 16000000 else "",
        "",
        num_warps=16,
        grid=(np,),
        warmup=False,
    )
    return (b, output, attn_mask)


__all__ = ["pad_sequence_with_mask"]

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

"""fused_gate_sigmoid_mul_add for CDNA3 (gfx942).

The generic launch uses 32 warps from 2048 rows or past 4096 columns. On
64-lane waves that is 2048 threads per program, over the 1024-thread
workgroup limit, so those shapes fail to launch. The generic row kernel runs
here with about 32 values per thread: 4 warps up to 8192 columns, 8 up to
16384 and 16 beyond, and 2 warps for rows of up to 2048 columns from 2048
rows on. Up to 64 rows every width from 2048 to 7168 stays at the launch
floor, 4096 x 7168 bf16 moves its four tensors in about 1.15x the time of a
copy of the same bytes, and past 8192 columns it stays within about 6% of
the generic launch where that one runs (up to 128 rows).
"""

import torch

from flaggems_sglang.ops.fused_gate_sigmoid_mul_add import _row


def fused_gate_sigmoid_mul_add(
    hidden_states, gate_weight, shared_output, final_hidden_states
):
    n, d = hidden_states.shape
    output = torch.empty(
        (n, d),
        dtype=final_hidden_states.dtype,
        device=final_hidden_states.device,
    )
    if not n or not d:
        return output
    b = 1 << (d - 1).bit_length()
    if n >= 2048 and d <= 2048:
        warps = 2
    else:
        warps = min(16, max(4, b // 2048))
    _row.run(
        hidden_states,
        gate_weight,
        shared_output,
        final_hidden_states,
        output,
        d,
        (
            hidden_states.stride(),
            gate_weight.stride(),
            shared_output.stride(),
            final_hidden_states.stride(),
        ),
        b,
        grid=(n,),
        warmup=False,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return output


__all__ = ["fused_gate_sigmoid_mul_add"]

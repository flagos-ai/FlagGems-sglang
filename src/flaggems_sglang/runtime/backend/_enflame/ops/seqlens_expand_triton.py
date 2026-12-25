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

"""SGLang v0.5.18 sequence-length expansion for accelerator tensors.

See python/sglang/kernels/ops/attention/pad.py, lines 327-390.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _seqlens_expand_triton_kernel(
    extend_seq_lens_ptr,
    seq_lens_ptr,
    offsets_ptr,
    output_ptr,
    N,
    qo_stride,
    kv_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid >= N:
        return

    qo_len = tl.load(extend_seq_lens_ptr + pid * qo_stride)
    kv_len = tl.load(seq_lens_ptr + pid * kv_stride)

    start = kv_len - qo_len + 1
    out_offset = tl.load(offsets_ptr + pid)

    offs = tl.arange(0, BLOCK)
    mask = offs < qo_len

    values = tl.maximum(start + offs, 0)
    tl.store(output_ptr + out_offset + offs, values, mask=mask)


def seqlens_expand_triton(
    extend_seq_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    total_len: int,
    max_q_len: int,
):
    assert extend_seq_lens.device.type not in ("cpu", "meta")
    assert seq_lens.device.type not in ("cpu", "meta")

    N = extend_seq_lens.numel()

    offsets = torch.zeros(
        N + 1, device=extend_seq_lens.device, dtype=torch.int32
    )
    offsets[1:] = torch.cumsum(extend_seq_lens, dim=0)
    output = torch.empty(
        total_len, device=extend_seq_lens.device, dtype=torch.int32
    )
    # Nothing to write; next_power_of_2(0) would make tl.arange(0, 0) fail.
    if N == 0 or total_len == 0 or max_q_len == 0:
        return output

    BLOCK = triton.next_power_of_2(max_q_len)
    grid = (N,)

    _seqlens_expand_triton_kernel[grid](
        extend_seq_lens,
        seq_lens,
        offsets,
        output,
        N,
        extend_seq_lens.stride(0),
        seq_lens.stride(0),
        BLOCK=BLOCK,
    )

    return output


__all__ = ["seqlens_expand_triton"]

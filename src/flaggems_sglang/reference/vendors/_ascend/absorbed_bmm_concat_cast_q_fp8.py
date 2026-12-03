# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License")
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

"""Ascend-friendly reference for kvcache/absorbed_bmm_concat_cast_q_fp8.

The math is identical to the default reference: an fp32 absorbed bmm rounded
to bf16, cast into the padded fp8 output next to the rope half. Neither the
bf16 -> fp8 narrow cast nor fp8 slice copy_ is implemented by aclnn on
device, so the narrow cast runs on CPU (byte-exact) and the raw bytes are
written back through a uint8 view, which ViewCopy does support; the padding
the kernel never touches is preserved by operating in place on a clone of
the input.
"""

import torch


def reference(q_fp8_pad, q_nope, w_kc, q_rope, num_heads):
    out = q_fp8_pad.clone()
    num_tokens = q_nope.shape[0]
    n_dim = w_kc.shape[-1]

    # Absorbed bmm in fp32, rounded to bf16, then cast to fp8: the same three
    # rounding stages the kernel epilogue uses. Both roundings matter.
    nope = torch.einsum(
        "thk,hkn->thn", q_nope.to(torch.float32), w_kc.to(torch.float32)
    ).to(torch.bfloat16)
    nope_fp8 = nope.cpu().to(out.dtype).npu()

    # aclnnInplaceCopy has no fp8e4m3fn kernel on Ascend for ViewCopy: write
    # the raw bytes through a uint8 view instead.
    out_u8 = out.view(torch.uint8)
    nope_u8 = nope_fp8.view(torch.uint8)
    rope_u8 = q_rope.cpu().to(out.dtype).npu().view(torch.uint8)
    out_u8[:num_tokens, :num_heads, :n_dim] = nope_u8
    out_u8[:num_tokens, :num_heads, n_dim:] = rope_u8
    # Rows and heads outside [:num_tokens, :num_heads] are padding the kernel
    # never writes, so they keep whatever q_fp8_pad held.
    return out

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

"""Ascend-friendly reference for kvcache/set_mla_kv_buffer_fp8_quant.

The math is unchanged from the default reference; only the fp8 write path
differs. ``aclnnIndexPutImpl`` has no fp8e4m3fn kernel on NPU, so the quantized
rows are written through the buffer's uint8 view, one byte plane at a time.
The bytes are produced on CPU (aclnnInplaceCopy has no fp8 kernel either,
so the narrow cast cannot run on device).
"""

import torch


def reference(kv_buffer, loc, cache_k_nope, cache_k_rope, fp8_dtype):
    out = kv_buffer.clone()
    view = out.view(torch.uint8)
    row = torch.cat([cache_k_nope, cache_k_rope], dim=-1)
    # fp8 casts must happen off-device on Ascend.
    row_f = row.float().cpu().to(fp8_dtype).view(torch.uint8).npu()
    loc64 = loc.to(torch.int64)
    cols = torch.arange(view.shape[-1], device=view.device)
    payload = torch.cat(
        [
            row_f[:, : view.shape[-1]],
            row_f[:, view.shape[-1] :],
        ],
        dim=-1,
    )
    view[loc64.unsqueeze(-1), cols.unsqueeze(0)] = payload
    return out


__all__ = ["reference"]

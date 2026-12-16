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

"""Expand pooled DSA indices and append the unpooled tail in one launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(pooled, lengths, out, rows, active_rows, stride: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, 2048)
    live = row < active_rows
    length = tl.load(lengths + row, live, 0)
    group = tl.load(pooled + row * stride + idx // 4, live, -1)
    valid = live & (group >= 0) & (group < length // 4)
    tl.store(out + row * 2056 + idx, tl.where(valid, group * 4 + idx % 4, -1))
    tail = tl.arange(0, 8)
    token = length - length % 4 + tail
    tl.store(
        out + row * 2056 + 2048 + tail,
        tl.where(live & (token < length), token, -1),
    )


def glm53_expand_pooled_topk(pooled, lengths, active_rows):
    """Expand [rows, 512] pool IDs to 2056 slots including the raw tail.

    Each valid group contributes four token positions. The last eight slots
    hold up to three tail indices. The inactive suffix, invalid IDs, and
    unused tail positions are written as -1.
    """
    if (
        pooled.ndim != 2
        or pooled.shape[1] != 512
        or pooled.device.type != "npu"
        or pooled.dtype != torch.int32
        or pooled.stride(1) != 1
        or lengths.shape != (pooled.shape[0],)
        or lengths.device != pooled.device
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
        or not 0 <= active_rows <= pooled.shape[0]
    ):
        raise ValueError(
            "expected Ascend INT32 pooled rows and causal lengths"
        )
    rows = pooled.shape[0]
    out = torch.empty((rows, 2056), dtype=torch.int32, device=pooled.device)
    if rows:
        with torch.npu.device(pooled.device):
            _expand[(rows,)](
                pooled, lengths, out, rows, active_rows, pooled.stride(0)
            )
    return out


__all__ = ["glm53_expand_pooled_topk"]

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

"""fill_padded_rows for CDNA3 (gfx942).

The generic flat pass launches 32 warps for tensors above 1024 elements. A
gfx942 wave has 64 lanes, so that is 2048 threads per program, over the
1024-thread workgroup limit, and the launch fails. The same flat kernels run
here with 4 warps: 1024-wide blocks up to 64K elements, where every size sits
at the launch floor, and 4096-wide blocks beyond, 16 elements per thread,
which copy an unpadded 128-512 MB bf16 tensor at 3.0-3.2 TB/s. Row-strided
inputs keep the generic 2D kernel, which launches 4 warps.
"""

import torch
import triton

from flaggems_sglang.ops.fill_padded_rows import (
    _fill_pad_rows_flat_kernel,
    _fill_pad_rows_flat_kernel_i64,
)
from flaggems_sglang.ops.fill_padded_rows import fill_padded_rows as _generic


def fill_padded_rows(x, num_token_non_padded, fill_value):
    if not x.is_contiguous():
        return _generic(x, num_token_non_padded, fill_value)
    out = torch.empty_like(x)
    _, n_cols = out.shape
    total = out.numel()
    if total == 0:
        return out
    kernel = (
        _fill_pad_rows_flat_kernel
        if total <= 0x7FFFFFFF
        else _fill_pad_rows_flat_kernel_i64
    )
    block = 1024 if total <= 65536 else 4096
    kernel[(triton.cdiv(total, block),)](
        x,
        out,
        num_token_non_padded,
        total,
        n_cols,
        fill_value,
        BLOCK=block,
        num_warps=4,
    )
    return out


__all__ = ["fill_padded_rows"]

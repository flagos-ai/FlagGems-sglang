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

"""Reduce only the GLM FP8 routes owned by the current EP rank."""

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["rows"], do_not_specialize_on_alignment=["rows"]
)
def _sparse_route_reduce(
    A,
    E,
    Out,
    rows,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    UNROLL: tl.constexpr,
):
    col = tl.program_id(1) * N + tl.arange(0, N)
    row = tl.program_id(0) * M + tl.arange(0, M)
    valid = row < rows
    acc = tl.full((M, N), 0.0, tl.float32)
    for slot in tl.range(0, 8, loop_unroll_factor=UNROLL):
        owner = tl.load(E + row * 8 + slot, valid, other=-1)
        values = tl.load(
            A + ((row[:, None] * 8 + slot) * 4096 + col[None, :]),
            (owner >= 0)[:, None] & valid[:, None],
            other=0,
        )
        acc += values.to(tl.float32)
    tl.store(
        Out + row[:, None] * 4096 + col[None, :], acc * SCALE, valid[:, None]
    )


def glm53_sparse_route_reduce(routes, local_ids, output, *, scale=2.5):
    """Skip nonlocal routes represented by -1 and retain the FP32 reduction order."""
    rows = routes.size(0)
    if (
        not routes.is_cuda
        or routes.shape != (rows, 8, 4096)
        or routes.dtype != torch.bfloat16
        or local_ids.shape != (rows, 8)
        or local_ids.dtype not in (torch.int32, torch.int64)
        or output.shape != (rows, 4096)
        or output.dtype != routes.dtype
        or any(
            not t.is_contiguous() or t.device != routes.device
            for t in (routes, local_ids, output)
        )
        or scale not in (1.0, 2.5)
    ):
        raise ValueError(
            "expected contiguous GLM local route indices and BF16 route output"
        )
    block_m, block_n, warps, unroll = 1, 1024, 4, 8
    if rows:
        _sparse_route_reduce[(triton.cdiv(rows, block_m), 4096 // block_n)](
            routes,
            local_ids,
            output,
            rows,
            scale,
            block_m,
            block_n,
            unroll,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return output


__all__ = ["glm53_sparse_route_reduce"]

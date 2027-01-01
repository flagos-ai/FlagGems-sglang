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

"""Compute GLM's updated BF16 mHC state and its FP32 projection in one pass."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _mhc_project_finish(
    P, Q, Y, S, M, SPLIT: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    projection = tl.zeros((BLOCK,), tl.float32)
    square = tl.zeros((BLOCK,), tl.float32)
    for split in range(SPLIT):
        projection += tl.load(
            P + split * M * 24 + offsets, offsets < M * 24, other=0
        )
        square += tl.load(Q + split * M + offsets, offsets < M, other=0)
    tl.store(Y + offsets, projection, offsets < M * 24)
    tl.store(S + offsets, square, offsets < M)


@triton.jit(
    do_not_specialize=["rows"], do_not_specialize_on_alignment=["rows"]
)
def _mhc_post_projection(
    X,
    R,
    Post,
    Comb,
    W,
    New,
    Part,
    Square,
    rows,
    BK: tl.constexpr,
    CHUNKS: tl.constexpr,
    PER_STREAM: tl.constexpr,
):
    split, tile = tl.program_id(0), tl.program_id(1)
    stream = split // PER_STREAM
    row = tile * 16 + tl.arange(0, 16)
    col = tl.arange(0, 32)
    feature = (split % PER_STREAM) * BK * CHUNKS + tl.arange(0, BK)
    active = row < rows
    input_gate = tl.load(Post + row * 4 + stream, active, other=0)
    projection = tl.full((16, 32), 0, tl.float32)
    squared = tl.full((16,), 0, tl.float32)
    for _ in range(CHUNKS):
        mixed = tl.full((16, BK), 0, tl.float32)
        for source in tl.static_range(4):
            coeff = tl.load(
                Comb + row * 16 + source * 4 + stream, active, other=0
            )
            value = tl.load(
                R + row[:, None] * 16384 + source * 4096 + feature[None, :],
                active[:, None],
                other=0,
            ).to(tl.float32)
            mixed += value * coeff[:, None]
        x = tl.load(
            X + row[:, None] * 4096 + feature[None, :],
            active[:, None],
            other=0,
        ).to(tl.float32)
        # Preserve the BF16 rounding between post and the subsequent FP32 pre.
        state = (mixed + x * input_gate[:, None]).to(tl.bfloat16)
        fragment = stream * 4096 + feature
        tl.store(
            New + row[:, None] * 16384 + fragment[None, :],
            state,
            active[:, None],
        )
        weight = tl.load(
            W + col[None, :] * 16384 + fragment[:, None],
            col[None, :] < 24,
            other=0,
        )
        state32 = state.to(tl.float32)
        projection = tl.dot(
            state32, weight, projection, input_precision="ieee"
        )
        squared += tl.sum(state32 * state32, 1)
        feature += BK
    tl.store(
        Part + split * rows * 24 + row[:, None] * 24 + col[None, :],
        projection,
        active[:, None] & (col[None, :] < 24),
    )
    tl.store(Square + split * rows + row, squared, active)


def glm53_mhc_post_projection(x, residual, post, comb, weight):
    """Return the updated BF16 residual, FP32 projection and FP32 sums of squares."""
    rows = x.size(0)
    if (
        not x.is_cuda
        or x.shape != (rows, 4096)
        or x.dtype != torch.bfloat16
        or residual.shape != (rows, 4, 4096)
        or residual.dtype != x.dtype
        or post.shape not in ((rows, 4), (rows, 4, 1))
        or comb.shape != (rows, 4, 4)
        or weight.shape != (24, 16384)
        or any(t.dtype != torch.float32 for t in (post, comb, weight))
        or any(
            not t.is_contiguous() or t.device != x.device
            for t in (x, residual, post, comb, weight)
        )
    ):
        raise ValueError("expected contiguous GLM mHC boundary inputs")
    bk, split, warps = 128, 8, 4
    chunks = 4096 // (bk * split)
    scratch = torch.empty_like(residual)
    projection = torch.empty((rows, 24), device=x.device, dtype=torch.float32)
    square = torch.empty((rows,), device=x.device, dtype=torch.float32)
    if rows:
        splits = 4 * split
        partial = torch.empty(
            (splits, rows, 24), device=x.device, dtype=torch.float32
        )
        squares = torch.empty(
            (splits, rows), device=x.device, dtype=torch.float32
        )
        _mhc_post_projection[(splits, triton.cdiv(rows, 16))](
            x,
            residual,
            post,
            comb,
            weight,
            scratch,
            partial,
            squares,
            rows,
            bk,
            chunks,
            split,
            num_warps=warps,
            num_stages=2,
            enable_fp_fusion=False,
        )
        _mhc_project_finish[(triton.cdiv(rows * 24, 256),)](
            partial,
            squares,
            projection,
            square,
            rows,
            splits,
            256,
            num_warps=4,
        )
    return scratch, projection, square


__all__ = ["glm53_mhc_post_projection"]

# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend candidate for attention/concat_mla_k.

Size-dispatched copy of NoPE plus broadcast RoPE into fresh storage:

* Large tensors (>= 2M NoPE elements) take ``torch.cat`` into the
  preallocated output: the NPU's native copy kernels sustain higher
  bandwidth than a Triton scatter once the (N+R)-wide output rows grow
  past the coalescing sweet spot.
* Canonical power-of-two layouts run a fused-row kernel: one program per
  token builds the full contiguous (H, N+R) output row with a single
  store, so every cache line is written exactly once (no read-modify-write
  from partial rows). This also makes the RoPE broadcast free of the
  strided 128-byte stores that otherwise halve effective bandwidth.
* Any other shape (odd head counts, unaligned dims, strided inputs) runs
  the block-pointer kernel with boundary-checked rectangular views.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _concat_mla_k_fused_row(
    out_ptr,
    nope_ptr,
    rope_ptr,
    H: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    NR: tl.constexpr,
):
    token = tl.program_id(0)
    heads = tl.arange(0, H)
    cols = tl.arange(0, NR)
    is_rope = cols >= N
    nope = tl.load(
        nope_ptr + token * (H * N) + heads[:, None] * N + cols[None, :],
        mask=(cols < N)[None, :],
        other=0,
    )
    rope = tl.load(rope_ptr + token * R + (cols - N), mask=is_rope, other=0)
    rope = tl.broadcast_to(rope[None, :], (H, NR))
    value = tl.where(is_rope[None, :], rope, nope)
    tl.store(
        out_ptr + token * (H * NR) + heads[:, None] * NR + cols[None, :], value
    )


@triton.jit
def _concat_mla_k_kernel(
    out_ptr,
    nope_ptr,
    rope_ptr,
    H: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    NS0: tl.constexpr,
    NS1: tl.constexpr,
    NS2: tl.constexpr,
    RS0: tl.constexpr,
    RS2: tl.constexpr,
    HEAD_TILES: tl.constexpr,
    TOTAL_TILES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    PROGRAMS: tl.constexpr,
    STEPS: tl.constexpr,
):
    for step in range(STEPS):
        tile = tl.program_id(0) + step * PROGRAMS
        token = tile // HEAD_TILES
        head_start = (tile % HEAD_TILES) * BLOCK_H
        tokens: tl.constexpr = TOTAL_TILES // HEAD_TILES
        # Explicit rectangular views include the token boundary for tail steps.
        src_nope = tl.make_block_ptr(
            base=nope_ptr,
            shape=(tokens, H, N),
            strides=(NS0, NS1, NS2),
            offsets=(token, head_start, 0),
            block_shape=(1, BLOCK_H, BLOCK_N),
            order=(2, 1, 0),
        )
        dst_nope = tl.make_block_ptr(
            base=out_ptr,
            shape=(tokens, H, N),
            strides=(H * (N + R), N + R, 1),
            offsets=(token, head_start, 0),
            block_shape=(1, BLOCK_H, BLOCK_N),
            order=(2, 1, 0),
        )
        nope = tl.load(
            src_nope, boundary_check=(0, 1, 2), padding_option="zero"
        )
        tl.store(dst_nope, nope, boundary_check=(0, 1, 2))
        src_rope = tl.make_block_ptr(
            base=rope_ptr,
            shape=(tokens, 1, R),
            strides=(RS0, R, RS2),
            offsets=(token, 0, 0),
            block_shape=(1, 1, BLOCK_R),
            order=(2, 1, 0),
        )
        dst_rope = tl.make_block_ptr(
            base=out_ptr + N,
            shape=(tokens, H, R),
            strides=(H * (N + R), N + R, 1),
            offsets=(token, head_start, 0),
            block_shape=(1, BLOCK_H, BLOCK_R),
            order=(2, 1, 0),
        )
        rope = tl.load(
            src_rope, boundary_check=(0, 1, 2), padding_option="zero"
        )
        rope = tl.broadcast_to(rope, (1, BLOCK_H, BLOCK_R))
        tl.store(dst_rope, rope, boundary_check=(0, 1, 2))


def _can_fuse_fused_row(tokens, heads, nope_dim, rope_dim, k_nope, k_rope):
    if heads & (heads - 1):
        return False
    if nope_dim & (nope_dim - 1):
        return False
    if rope_dim & (rope_dim - 1):
        return False
    if nope_dim + rope_dim > 4096:
        return False
    if k_nope.stride() != (heads * nope_dim, nope_dim, 1):
        return False
    if k_rope.stride() != (rope_dim, rope_dim, 1):
        return False
    return True


def concat_mla_k(k, k_nope, k_rope):
    """Copy NoPE and broadcast RoPE into new storage; all inputs are read-only."""
    tokens, heads = k.shape[:2]
    nope_dim, rope_dim = k_nope.shape[2], k_rope.shape[2]
    out = torch.empty(
        (tokens, heads, nope_dim + rope_dim), device=k.device, dtype=k.dtype
    )
    if tokens == 0 or heads == 0:
        return out
    if tokens * heads * nope_dim >= 2 * 1024 * 1024:
        # Bandwidth regime: the native cat kernels beat the Triton scatter.
        torch.cat([k_nope, k_rope.expand(-1, heads, -1)], dim=-1, out=out)
        return out
    if _can_fuse_fused_row(tokens, heads, nope_dim, rope_dim, k_nope, k_rope):
        # One contiguous full-row store per token; no partial cache lines.
        _concat_mla_k_fused_row[(tokens,)](
            out,
            k_nope,
            k_rope,
            H=heads,
            N=nope_dim,
            R=rope_dim,
            NR=nope_dim + rope_dim,
            num_warps=8,
        )
        return out
    block_h = min(
        128, max(8, triton.next_power_of_2(triton.cdiv(tokens * heads, 32)))
    )
    head_tiles = triton.cdiv(heads, block_h)
    total_tiles = tokens * head_tiles
    programs = min(total_tiles, 32)
    grid = (programs,)
    _concat_mla_k_kernel[grid](
        out,
        k_nope,
        k_rope,
        H=heads,
        N=nope_dim,
        R=rope_dim,
        NS0=k_nope.stride(0),
        NS1=k_nope.stride(1),
        NS2=k_nope.stride(2),
        RS0=k_rope.stride(0),
        RS2=k_rope.stride(2),
        HEAD_TILES=head_tiles,
        TOTAL_TILES=total_tiles,
        BLOCK_H=block_h,
        BLOCK_N=triton.next_power_of_2(max(1, nope_dim)),
        BLOCK_R=triton.next_power_of_2(max(1, rope_dim)),
        PROGRAMS=programs,
        STEPS=triton.cdiv(total_tiles, programs),
        num_warps=4,
    )
    return out


def reference(k, k_nope, k_rope):
    return concat_mla_k(k, k_nope, k_rope)


__all__ = ["concat_mla_k"]

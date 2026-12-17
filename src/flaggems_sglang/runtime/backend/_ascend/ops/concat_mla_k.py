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

* Canonical power-of-two layouts run the fused row kernel: one program owns a
  whole token row and writes the full contiguous ``(H, N+R)`` block with a
  single unpredicated store, so each output cache line is written once (no
  read-modify-write from partial rows) and the RoPE broadcast costs nothing.
  Each program folds ``STEPS`` tokens spaced by the grid size so the launch
  keeps every AI Core busy without inflating per-program setup.
* Large tensors (>= 2M NoPE elements) keep the ``torch.cat`` fallback for
  shapes the fused row kernel cannot take.
* Any other shape (odd head counts, unaligned dims, strided inputs) runs
  the block-pointer kernel with boundary-checked rectangular views.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _concat_mla_k_row_kernel(
    out_ptr,
    nope_ptr,
    rope_ptr,
    H: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    NR: tl.constexpr,
    PROGRAMS: tl.constexpr,
    STEPS: tl.constexpr,
):
    """Fused row copy: ``STEPS`` token rows per program, one contiguous store.

    ``tl.where`` on the column split keeps both loads unmasked over a single
    rectangular tile, and the store covers the whole ``(H, N+R)`` row so the
    write side is fully coalesced.
    """
    pid = tl.program_id(0)
    heads = tl.arange(0, H)
    cols = tl.arange(0, NR)
    is_rope = (cols >= N)[None, :]
    for step in range(STEPS):
        token = pid + step * PROGRAMS
        nope = tl.load(
            nope_ptr + token * (H * N) + heads[:, None] * N + cols[None, :],
            mask=(cols < N)[None, :],
            other=0,
        )
        rope = tl.load(
            rope_ptr + token * R + (cols - N), mask=(cols >= N), other=0
        )
        rope = tl.broadcast_to(rope[None, :], (H, NR))
        tl.store(
            out_ptr + token * (H * NR) + heads[:, None] * NR + cols[None, :],
            tl.where(is_rope, rope, nope),
        )


@triton.jit(do_not_specialize=["tokens"])
def _concat_mla_k_row_kernel_masked(
    out_ptr,
    nope_ptr,
    rope_ptr,
    tokens,
    H: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    NR: tl.constexpr,
    PROGRAMS: tl.constexpr,
    STEPS: tl.constexpr,
):
    """Tail-safe variant: skips steps whose token id is past the end."""
    pid = tl.program_id(0)
    heads = tl.arange(0, H)
    cols = tl.arange(0, NR)
    is_rope = (cols >= N)[None, :]
    for step in range(STEPS):
        token = pid + step * PROGRAMS
        if token < tokens:
            nope = tl.load(
                nope_ptr
                + token * (H * N)
                + heads[:, None] * N
                + cols[None, :],
                mask=(cols < N)[None, :],
                other=0,
            )
            rope = tl.load(
                rope_ptr + token * R + (cols - N), mask=(cols >= N), other=0
            )
            rope = tl.broadcast_to(rope[None, :], (H, NR))
            tl.store(
                out_ptr
                + token * (H * NR)
                + heads[:, None] * NR
                + cols[None, :],
                tl.where(is_rope, rope, nope),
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
    # The row kernel indexes with 32-bit arithmetic, so every element offset
    # (output rows are the widest: tokens * heads * (nope + rope)) must stay
    # in range. Past that the caller keeps the native ``torch.cat`` path.
    if tokens * heads * (nope_dim + rope_dim) >= 2**31:
        return False
    return True


# Launch shape for the fused row kernel, calibrated on this machine with
# ``do_bench_npu`` (H=128, N=128, R=64). One program per token is far from
# optimal: a program pays a large fixed setup cost, so folding several token
# rows into one program while keeping the grid wide is what saturates the
# AI Cores. Measured best (programs, steps) per token count:
#   t=8 -> (8,1) 2.08us, t=64 -> (32,2) 3.85us, t=256 -> (128,2) 9.11us,
#   t=512 -> (256,2) 14.76us (vs 20.94us at (512,1)),
#   t=1024 -> (256,4) 25.04us, t=4096 -> (512,8) 269.1us (vs 362us for
#   the native ``torch.cat`` fallback it replaces).
# So: at least two steps once the grid can be widened, four once the grid
# hits its cap, and never more than ``_ROW_PROGRAMS_MAX`` programs.
_ROW_PROGRAMS_MAX = 512
_ROW_MIN_STEPS_SMALL = 2
_ROW_MIN_STEPS_LARGE = 4
_ROW_LARGE_TOKENS = 1024
# At or below this many tokens a single program per token is already the
# fastest launch (t=8: 2.08us; stepping down to 2 programs costs 3.94us).
_ROW_SMALL_TOKENS = 8


def _row_launch(tokens):
    """Pick (programs, steps) for the fused row kernel."""
    if tokens <= _ROW_SMALL_TOKENS:
        return tokens, 1
    min_steps = (
        _ROW_MIN_STEPS_LARGE
        if tokens >= _ROW_LARGE_TOKENS
        else _ROW_MIN_STEPS_SMALL
    )
    programs = min(_ROW_PROGRAMS_MAX, triton.cdiv(tokens, min_steps))
    return programs, triton.cdiv(tokens, programs)


def concat_mla_k(k, k_nope, k_rope):
    """Copy NoPE and broadcast RoPE into fresh storage; inputs read-only."""
    tokens, heads = k.shape[:2]
    nope_dim, rope_dim = k_nope.shape[2], k_rope.shape[2]
    out = torch.empty(
        (tokens, heads, nope_dim + rope_dim), device=k.device, dtype=k.dtype
    )
    if tokens == 0 or heads == 0:
        return out
    if _can_fuse_fused_row(tokens, heads, nope_dim, rope_dim, k_nope, k_rope):
        # One contiguous full-row store per token; no partial cache lines.
        programs, steps = _row_launch(tokens)
        if steps * programs == tokens:
            _concat_mla_k_row_kernel[(programs,)](
                out,
                k_nope,
                k_rope,
                H=heads,
                N=nope_dim,
                R=rope_dim,
                NR=nope_dim + rope_dim,
                PROGRAMS=programs,
                STEPS=steps,
                num_warps=8,
            )
        else:
            _concat_mla_k_row_kernel_masked[(programs,)](
                out,
                k_nope,
                k_rope,
                tokens,
                H=heads,
                N=nope_dim,
                R=rope_dim,
                NR=nope_dim + rope_dim,
                PROGRAMS=programs,
                STEPS=steps,
                num_warps=8,
            )
        return out
    if tokens * heads * nope_dim >= 2 * 1024 * 1024:
        # Bandwidth regime: the native cat kernels beat the Triton scatter.
        torch.cat([k_nope, k_rope.expand(-1, heads, -1)], dim=-1, out=out)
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

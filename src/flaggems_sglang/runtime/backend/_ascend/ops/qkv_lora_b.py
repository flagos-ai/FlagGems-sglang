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

"""Ascend candidate for lora/qkv_lora_b.

Two execution paths:

* A fast two-kernel Triton path for the canonical unpermuted layout. The even
  kernel computes full BLOCK_S x BLOCK_N GEMM tiles on the cube units with
  affine (ungathered) loads; a small cleanup kernel handles the L-shaped
  remainder of every (segment, slice) pair with masked loads. Rank-0 adapters
  fall back to a plain base copy inside the cleanup kernel.
* A torch path (expanded weights + ``torch.addmm`` per segment) for permuted
  batches and exotic ranks. It keeps one fp32 epilogue rounding per segment,
  which matches the reference within the bf16 tolerance.

The even kernel keeps its early-return guards (segment tail, slice tail,
rank == 0) even though every launched tile is either fully live or fully
dead: with the guards removed, the BiSheng backend miscompiles this tile
shape (outputs of full tiles are silently corrupted), so they are load
bearing on this chip.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_lora_b_even(
    x_ptr,
    weights_ptr,
    base_ptr,
    out_ptr,
    seg_indptr_ptr,
    weight_indices_ptr,
    lora_ranks_ptr,
    scalings_ptr,
    output_offsets_ptr,
    STRIDE_X_ROW: tl.constexpr,
    STRIDE_W_ADAPTER: tl.constexpr,
    STRIDE_W_OUT: tl.constexpr,
    STRIDE_W_RANK: tl.constexpr,
    STRIDE_OUT_ROW: tl.constexpr,
    STRIDE_SEG: tl.constexpr,
    STRIDE_WIDX: tl.constexpr,
    STRIDE_RANKS: tl.constexpr,
    STRIDE_OFFSETS: tl.constexpr,
    R: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    N_TILES: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    batch_slice_id = tl.program_id(1)
    batch_id = batch_slice_id // NUM_SLICES
    slice_id = batch_slice_id % NUM_SLICES
    tile_s = tl.program_id(0) // N_TILES
    tile_n = tl.program_id(0) % N_TILES

    seg_start = tl.load(seg_indptr_ptr + batch_id * STRIDE_SEG)
    seg_end = tl.load(seg_indptr_ptr + (batch_id + 1) * STRIDE_SEG)
    weight_index = tl.load(weight_indices_ptr + batch_id * STRIDE_WIDX)
    rank = tl.load(lora_ranks_ptr + weight_index * STRIDE_RANKS)
    scaling = tl.load(scalings_ptr + weight_index)
    output_start = tl.load(output_offsets_ptr + slice_id * STRIDE_OFFSETS)
    output_end = tl.load(output_offsets_ptr + (slice_id + 1) * STRIDE_OFFSETS)

    if (tile_s + 1) * BLOCK_S > seg_end - seg_start:
        return
    if (tile_n + 1) * BLOCK_N > output_end - output_start:
        return
    if rank == 0:
        return

    rows = seg_start + tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    cols_n = output_start + tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cols_r = tl.arange(0, BLOCK_R)

    x_tile = tl.load(
        x_ptr + rows[:, None] * STRIDE_X_ROW + (slice_id * R + cols_r[None, :])
    )
    weight_tile = tl.load(
        weights_ptr
        + weight_index * STRIDE_W_ADAPTER
        + cols_r[:, None] * STRIDE_W_RANK
        + cols_n[None, :] * STRIDE_W_OUT
    )
    accumulator = tl.dot(x_tile, weight_tile)
    base = tl.load(base_ptr + rows[:, None] * STRIDE_OUT_ROW + cols_n[None, :])
    result = base + accumulator * scaling
    tl.store(
        out_ptr + rows[:, None] * STRIDE_OUT_ROW + cols_n[None, :], result
    )


@triton.jit
def _qkv_lora_b_cleanup(
    x_ptr,
    weights_ptr,
    base_ptr,
    out_ptr,
    seg_indptr_ptr,
    weight_indices_ptr,
    lora_ranks_ptr,
    scalings_ptr,
    output_offsets_ptr,
    STRIDE_X_ROW: tl.constexpr,
    STRIDE_W_ADAPTER: tl.constexpr,
    STRIDE_W_OUT: tl.constexpr,
    STRIDE_W_RANK: tl.constexpr,
    STRIDE_OUT_ROW: tl.constexpr,
    STRIDE_SEG: tl.constexpr,
    STRIDE_WIDX: tl.constexpr,
    STRIDE_RANKS: tl.constexpr,
    STRIDE_OFFSETS: tl.constexpr,
    R: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    TILES_S: tl.constexpr,
    TILES_N: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    batch_id = tl.program_id(0)
    slice_id = tl.program_id(1)

    seg_start = tl.load(seg_indptr_ptr + batch_id * STRIDE_SEG)
    seg_end = tl.load(seg_indptr_ptr + (batch_id + 1) * STRIDE_SEG)
    weight_index = tl.load(weight_indices_ptr + batch_id * STRIDE_WIDX)
    rank = tl.load(lora_ranks_ptr + weight_index * STRIDE_RANKS)
    scaling = tl.load(scalings_ptr + weight_index)
    output_start = tl.load(output_offsets_ptr + slice_id * STRIDE_OFFSETS)
    output_end = tl.load(output_offsets_ptr + (slice_id + 1) * STRIDE_OFFSETS)

    seg_len = seg_end - seg_start
    width = output_end - output_start
    cols_r = tl.arange(0, BLOCK_R)
    rank_mask = cols_r < R

    if rank == 0:
        # The even kernel skipped this segment entirely; restore the base rows.
        for st in range(0, TILES_S):
            rows = seg_start + st * BLOCK_S + tl.arange(0, BLOCK_S)
            row_mask = rows < seg_end
            for nt in range(0, TILES_N):
                cols = output_start + nt * BLOCK_N + tl.arange(0, BLOCK_N)
                col_mask = cols < output_end
                base = tl.load(
                    base_ptr + rows[:, None] * STRIDE_OUT_ROW + cols[None, :],
                    mask=row_mask[:, None] & col_mask[None, :],
                    other=0,
                )
                tl.store(
                    out_ptr + rows[:, None] * STRIDE_OUT_ROW + cols[None, :],
                    base,
                    mask=row_mask[:, None] & col_mask[None, :],
                )
        return

    row_tail = seg_start + (seg_len // BLOCK_S) * BLOCK_S
    col_tail = output_start + (width // BLOCK_N) * BLOCK_N

    # Partial rows x every column tile (masked GEMM on the segment tail).
    for nt in range(0, TILES_N):
        cols = output_start + nt * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < output_end
        rows = row_tail + tl.arange(0, BLOCK_S)
        row_mask = rows < seg_end
        x_tile = tl.load(
            x_ptr
            + rows[:, None] * STRIDE_X_ROW
            + (slice_id * R + cols_r[None, :]),
            mask=row_mask[:, None] & rank_mask[None, :],
            other=0,
        )
        weight_tile = tl.load(
            weights_ptr
            + weight_index * STRIDE_W_ADAPTER
            + cols_r[:, None] * STRIDE_W_RANK
            + cols[None, :] * STRIDE_W_OUT,
            mask=rank_mask[:, None] & col_mask[None, :],
            other=0,
        )
        acc = tl.dot(x_tile, weight_tile)
        base = tl.load(
            base_ptr + rows[:, None] * STRIDE_OUT_ROW + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0,
        )
        tl.store(
            out_ptr + rows[:, None] * STRIDE_OUT_ROW + cols[None, :],
            base + acc * scaling,
            mask=row_mask[:, None] & col_mask[None, :],
        )
    # Full rows x partial columns (masked GEMM on the slice tail).
    for st in range(0, TILES_S):
        rows = seg_start + st * BLOCK_S + tl.arange(0, BLOCK_S)
        row_mask = rows < seg_end
        cols = col_tail + tl.arange(0, BLOCK_N)
        col_mask = cols < output_end
        x_tile = tl.load(
            x_ptr
            + rows[:, None] * STRIDE_X_ROW
            + (slice_id * R + cols_r[None, :]),
            mask=row_mask[:, None] & rank_mask[None, :],
            other=0,
        )
        weight_tile = tl.load(
            weights_ptr
            + weight_index * STRIDE_W_ADAPTER
            + cols_r[:, None] * STRIDE_W_RANK
            + cols[None, :] * STRIDE_W_OUT,
            mask=rank_mask[:, None] & col_mask[None, :],
            other=0,
        )
        acc = tl.dot(x_tile, weight_tile)
        base = tl.load(
            base_ptr + rows[:, None] * STRIDE_OUT_ROW + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0,
        )
        tl.store(
            out_ptr + rows[:, None] * STRIDE_OUT_ROW + cols[None, :],
            base + acc * scaling,
            mask=row_mask[:, None] & col_mask[None, :],
        )


def _qkv_lora_b_torch(
    x,
    qkv_lora_b,
    batch_info,
    output_offset,
    base_output,
    output,
):
    """Fallback: expand weights to [num_lora, out_dim, n_slices*r] and run one
    ``torch.addmm`` per segment (one epilogue rounding, matches reference)."""
    seg_indptr = batch_info.seg_indptr
    weight_indices = batch_info.weight_indices
    lora_ranks = batch_info.lora_ranks
    scalings = batch_info.scalings
    num_lora, out_dim, r = qkv_lora_b.shape
    n_slices = output_offset.numel() - 1
    weight_expanded = torch.zeros(
        num_lora, out_dim, n_slices * r, device=x.device, dtype=x.dtype
    )
    for i in range(n_slices):
        o_start = int(output_offset[i].item())
        o_end = int(output_offset[i + 1].item())
        weight_expanded[:, o_start:o_end, i * r : (i + 1) * r] = qkv_lora_b[
            :, o_start:o_end, :
        ]
    permutation = batch_info.permutation
    for b in range(batch_info.bs):
        start = int(seg_indptr[b].item())
        end = int(seg_indptr[b + 1].item())
        if start == end:
            continue
        w_idx = int(weight_indices[b].item())
        if int(lora_ranks[w_idx].item()) == 0:
            output[start:end] = base_output[start:end]
            continue
        scaling = float(scalings[w_idx].item())
        if permutation is not None:
            rows = permutation[start:end].long()
            x_seg = x.index_select(0, rows)
            result = torch.addmm(
                base_output.index_select(0, rows),
                x_seg,
                weight_expanded[w_idx].t(),
                beta=1.0,
                alpha=scaling,
            )
            output.index_copy_(0, rows, result)
        else:
            torch.addmm(
                base_output[start:end],
                x[start:end],
                weight_expanded[w_idx].t(),
                beta=1.0,
                alpha=scaling,
                out=output[start:end],
            )


def qkv_lora_b(
    x, qkv_lora_b, batch_info, output_offset, max_qkv_out_dim, base_output
):
    rank = qkv_lora_b.shape[-1]
    n_slices = output_offset.numel() - 1
    batch_size = int(batch_info.bs)
    output = torch.empty_like(base_output)

    use_torch_path = (
        batch_info.permutation is not None
        or batch_size == 0
        or rank not in (16, 32, 64, 128)
    )
    if use_torch_path:
        _qkv_lora_b_torch(
            x,
            qkv_lora_b,
            batch_info,
            output_offset,
            base_output,
            output,
        )
        return output

    max_len = batch_info.max_len
    max_len = int(max_len) if max_len is not None else 0
    block_s = 128
    block_n = 256
    tiles_s = triton.cdiv(max_len, block_s)
    tiles_n = triton.cdiv(int(max_qkv_out_dim), block_n)
    grid = (tiles_s * tiles_n, batch_size * n_slices)
    stride_x = x.stride()
    stride_weights = qkv_lora_b.stride()
    stride_output = output.stride()

    kernel_kwargs = dict(
        STRIDE_X_ROW=stride_x[0],
        STRIDE_W_ADAPTER=stride_weights[0],
        STRIDE_W_OUT=stride_weights[1],
        STRIDE_W_RANK=stride_weights[2],
        STRIDE_OUT_ROW=stride_output[0],
        STRIDE_SEG=batch_info.seg_indptr.stride(0),
        STRIDE_WIDX=batch_info.weight_indices.stride(0),
        STRIDE_RANKS=batch_info.lora_ranks.stride(0),
        STRIDE_OFFSETS=output_offset.stride(0),
        R=rank,
        NUM_SLICES=n_slices,
    )

    _qkv_lora_b_even[grid](
        x,
        qkv_lora_b,
        base_output,
        output,
        batch_info.seg_indptr,
        batch_info.weight_indices,
        batch_info.lora_ranks,
        batch_info.scalings,
        output_offset,
        N_TILES=tiles_n,
        BLOCK_S=block_s,
        BLOCK_N=block_n,
        BLOCK_R=rank,
        num_warps=8,
        num_stages=1,
        **kernel_kwargs,
    )
    _qkv_lora_b_cleanup[(batch_size, n_slices)](
        x,
        qkv_lora_b,
        base_output,
        output,
        batch_info.seg_indptr,
        batch_info.weight_indices,
        batch_info.lora_ranks,
        batch_info.scalings,
        output_offset,
        TILES_S=tiles_s,
        TILES_N=tiles_n,
        BLOCK_S=block_s,
        BLOCK_N=block_n,
        BLOCK_R=rank,
        num_warps=4,
        num_stages=1,
        **kernel_kwargs,
    )
    return output


__all__ = ["qkv_lora_b"]

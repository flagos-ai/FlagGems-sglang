# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Copy activations between rank-major PCP and sequence-major KDA layouts."""

import torch
import triton
import triton.language as tl

__all__ = ["pcp_reorder_rows"]


@triton.jit(do_not_specialize=["length", "capacity"])
def _invert_gather_index(
    index, inverse, length, capacity, STRIDE: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source = tl.load(index + row * STRIDE, row < length, other=-1).to(tl.int64)
    tl.store(
        inverse + source,
        row,
        (row < length) & (source >= 0) & (source < capacity),
    )


@triton.jit(do_not_specialize=["input_rows", "output_rows", "shard_rows"])
def _reorder_rows(
    source,
    index,
    output,
    input_rows,
    output_rows,
    shard_rows,
    WIDTH: tl.constexpr,
    SOURCE_ROW_STRIDE: tl.constexpr,
    SOURCE_COL_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    PARTITIONS: tl.constexpr,
    HAS_INDEX: tl.constexpr,
    REVERSE: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COL_TILE: tl.constexpr,
    SMALL_OFFSETS: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.program_id(1) * COL_TILE + tl.arange(0, COL_TILE)
    if HAS_INDEX:
        source_row = tl.load(
            index + row * INDEX_STRIDE, row < output_rows, other=-1
        )
    elif REVERSE:
        rank = row // shard_rows
        source_row = (row % shard_rows) * PARTITIONS + rank
    else:
        source_row = (row % PARTITIONS) * shard_rows + row // PARTITIONS

    dst_mask = (row[:, None] < output_rows) & (col[None, :] < WIDTH)
    valid = (source_row >= 0) & (source_row < input_rows)
    if SMALL_OFFSETS:
        source_offset = source_row[:, None].to(tl.int32) * SOURCE_ROW_STRIDE
        output_offset = row[:, None] * WIDTH
        source_column = col[None, :] * SOURCE_COL_STRIDE
    else:
        source_offset = source_row[:, None].to(tl.int64) * SOURCE_ROW_STRIDE
        output_offset = row[:, None].to(tl.int64) * WIDTH
        source_column = col[None, :].to(tl.int64) * SOURCE_COL_STRIDE
    source_offset = source_offset + source_column
    values = tl.load(
        source + source_offset, dst_mask & valid[:, None], other=0
    )
    tl.store(output + output_offset + col[None, :], values, dst_mask)


def pcp_reorder_rows(
    source: torch.Tensor,
    output_rows: int,
    partitions: int,
    gather_index: torch.Tensor | None = None,
    *,
    reverse: bool = False,
) -> torch.Tensor:
    """Return the requested row order, zeroing reverse padding in the same pass.

    gather_index is the framework's injective sequence-to-rank-major map.
    Without it, the rank-major storage is uniform across all partitions.
    Both inputs retain their original contents, including on Graph replay.
    """
    input_rows, width = source.shape
    physical_rows = output_rows if reverse else input_rows
    logical_rows = input_rows if reverse else output_rows
    if partitions <= 0 or not 0 <= logical_rows <= physical_rows:
        raise ValueError("Invalid PCP physical and logical row counts")
    if gather_index is None and physical_rows % partitions:
        raise ValueError(
            "Uniform PCP rows must divide evenly across partitions"
        )
    if gather_index is not None and (
        gather_index.shape != (logical_rows,)
        or gather_index.dtype not in (torch.int32, torch.int64)
        or gather_index.device != source.device
        or max(physical_rows, logical_rows) >= 2**31
    ):
        raise ValueError("Invalid PCP gather index")

    output = source.new_empty((output_rows, width))
    if not output.numel():
        return output
    index = gather_index
    if index is not None and reverse:
        inverse = torch.full(
            (physical_rows,), -1, dtype=torch.int32, device=source.device
        )
        if logical_rows:
            _invert_gather_index[(triton.cdiv(logical_rows, 256),)](
                index,
                inverse,
                logical_rows,
                physical_rows,
                index.stride(0),
                256,
            )
        index = inverse

    row_tile, col_tile = 4, 512
    source_offset = max(0, input_rows - 1) * source.stride(0) + (
        width - 1
    ) * source.stride(1)
    small_offsets = max(source_offset, output.numel()) < 2**31
    _reorder_rows[
        (triton.cdiv(output_rows, row_tile), triton.cdiv(width, col_tile))
    ](
        source,
        source if index is None else index,
        output,
        input_rows,
        output_rows,
        physical_rows // partitions,
        width,
        *source.stride(),
        1 if index is None else index.stride(0),
        partitions,
        index is not None,
        reverse,
        row_tile,
        col_tile,
        small_offsets,
        num_warps=4,
        num_stages=1,
    )
    return output

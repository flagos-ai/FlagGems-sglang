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

import torch
import triton
import triton.language as tl

_PARTITION_SIZE = 16384
_HALF_PARTITION_SIZE = 8192
_INT64_STORAGE_IS_INT32 = False


@triton.jit
def _write_positions_and_draft(
    row,
    selected_index,
    positions_ptr,
    draft_tokens_ptr,
    out_positions_ptr,
    out_draft_tokens_ptr,
    stride_positions,
    stride_draft_batch,
    stride_draft_column,
    stride_out_draft_batch,
    stride_out_draft_column,
    DRAFT_SIZE: tl.constexpr,
    BLOCK_DRAFT: tl.constexpr,
    DRAFT_TOKEN_COLUMN: tl.constexpr,
    HAS_DRAFT_TOKENS: tl.constexpr,
):
    position = tl.load(positions_ptr + row * stride_positions)
    tl.store(out_positions_ptr + row, position + 1)

    if HAS_DRAFT_TOKENS:
        columns = tl.arange(0, BLOCK_DRAFT)
        mask = columns < DRAFT_SIZE
        values = tl.load(
            draft_tokens_ptr
            + row * stride_draft_batch
            + columns * stride_draft_column,
            mask=mask,
            other=0,
        )
        values = tl.where(
            columns == DRAFT_TOKEN_COLUMN,
            selected_index,
            values,
        )
        tl.store(
            out_draft_tokens_ptr
            + row * stride_out_draft_batch
            + columns * stride_out_draft_column,
            values,
            mask=mask,
        )


@triton.jit
def _draft_topk1_direct_kernel(
    logits_ptr,
    topk_index_ptr,
    positions_ptr,
    out_positions_ptr,
    stride_logits_batch,
    stride_positions,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_VOCAB: tl.constexpr,
):
    """Single-pass argmax for vocab <= BLOCK_VOCAB, one program per row.

    Writes only topk_index and out_positions; topk_p is filled separately
    (a tiny fill kernel is measurably cheaper than a third store stream in
    this kernel on Ascend).
    """
    row = tl.program_id(0)
    row_base = logits_ptr + row * stride_logits_batch
    columns = tl.arange(0, BLOCK_VOCAB)
    logits = tl.load(
        row_base + columns, mask=columns < VOCAB_SIZE, other=-float("inf")
    ).to(tl.float32)
    _, local_index = tl.max(
        logits,
        axis=0,
        return_indices=True,
        return_indices_tie_break_left=True,
    )
    tl.store(topk_index_ptr + row, local_index.to(tl.int64))
    tl.store(
        out_positions_ptr + row,
        tl.load(positions_ptr + row * stride_positions) + 1,
    )


@triton.jit
def _draft_topk1_direct_draft_kernel(
    logits_ptr,
    positions_ptr,
    draft_tokens_ptr,
    topk_p_ptr,
    topk_index_ptr,
    out_positions_ptr,
    out_draft_tokens_ptr,
    stride_logits_batch,
    stride_positions,
    stride_draft_batch,
    stride_draft_column,
    stride_out_draft_batch,
    stride_out_draft_column,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_VOCAB: tl.constexpr,
    DRAFT_SIZE: tl.constexpr,
    BLOCK_DRAFT: tl.constexpr,
    DRAFT_TOKEN_COLUMN: tl.constexpr,
):
    """Single-pass argmax for vocab <= BLOCK_VOCAB with the draft-token copy
    fused. Here the topk_p store is free (the draft copy already makes the
    epilogue multi-stream), so everything happens in one launch.
    """
    row = tl.program_id(0)
    row_base = logits_ptr + row * stride_logits_batch
    columns = tl.arange(0, BLOCK_VOCAB)
    logits = tl.load(
        row_base + columns, mask=columns < VOCAB_SIZE, other=-float("inf")
    ).to(tl.float32)
    _, local_index = tl.max(
        logits,
        axis=0,
        return_indices=True,
        return_indices_tie_break_left=True,
    )
    selected_index = local_index.to(tl.int64)
    tl.store(topk_p_ptr + row, 1.0)
    tl.store(topk_index_ptr + row, selected_index)
    tl.store(
        out_positions_ptr + row,
        tl.load(positions_ptr + row * stride_positions) + 1,
    )
    draft_columns = tl.arange(0, BLOCK_DRAFT)
    draft_mask = draft_columns < DRAFT_SIZE
    values = tl.load(
        draft_tokens_ptr
        + row * stride_draft_batch
        + draft_columns * stride_draft_column,
        mask=draft_mask,
        other=0,
    )
    values = tl.where(
        draft_columns == DRAFT_TOKEN_COLUMN, selected_index, values
    )
    tl.store(
        out_draft_tokens_ptr
        + row * stride_out_draft_batch
        + draft_columns * stride_out_draft_column,
        values,
        mask=draft_mask,
    )


@triton.jit
def _draft_topk1_partial_max_kernel(
    logits_ptr,
    partial_values_ptr,
    stride_logits_batch,
    VOCAB_SIZE: tl.constexpr,
    PARTITION_COUNT_POW2: tl.constexpr,
    BLOCK_VOCAB: tl.constexpr,
):
    """Pass 1 of the two-pass scheme: per-(row, partition) max value only.

    A 2D grid (row, partition) avoids runtime div/mod, and full partitions
    load unmasked, which is measurably faster on Ascend. Max-only (no index)
    keeps this pass near HBM bandwidth.
    """
    row = tl.program_id(0)
    partition = tl.program_id(1)
    row_base = logits_ptr + row * stride_logits_batch
    start = partition * BLOCK_VOCAB
    if start + BLOCK_VOCAB <= VOCAB_SIZE:
        logits = tl.load(row_base + start + tl.arange(0, BLOCK_VOCAB)).to(
            tl.float32
        )
    else:
        columns = start + tl.arange(0, BLOCK_VOCAB)
        logits = tl.load(
            row_base + columns,
            mask=columns < VOCAB_SIZE,
            other=-float("inf"),
        ).to(tl.float32)
    selected_value = tl.max(logits, axis=0)
    tl.store(
        partial_values_ptr + row * PARTITION_COUNT_POW2 + partition,
        selected_value,
    )


@triton.jit
def _draft_topk1_pick_winner_kernel(
    logits_ptr,
    partial_values_ptr,
    positions_ptr,
    draft_tokens_ptr,
    topk_p_ptr,
    topk_index_ptr,
    out_positions_ptr,
    out_draft_tokens_ptr,
    stride_logits_batch,
    stride_positions,
    stride_draft_batch,
    stride_draft_column,
    stride_out_draft_batch,
    stride_out_draft_column,
    VOCAB_SIZE: tl.constexpr,
    PARTITION_COUNT: tl.constexpr,
    PARTITION_COUNT_POW2: tl.constexpr,
    BLOCK_VOCAB: tl.constexpr,
    HALF_VOCAB: tl.constexpr,
    DRAFT_SIZE: tl.constexpr,
    BLOCK_DRAFT: tl.constexpr,
    DRAFT_TOKEN_COLUMN: tl.constexpr,
    HAS_DRAFT_TOKENS: tl.constexpr,
):
    """Pass 2: pick the winning partition from the stored maxes, then find
    the leftmost element equal to the global max within that partition,
    fused with the output epilogue.

    Tie-breaking matches torch.argmax: tied partitions resolve leftmost
    (tl.min over equal partition ids), partitions are contiguous ascending
    ranges, and within the winning partition the leftmost equal column wins
    (tl.min over equal column ids).
    """
    row = tl.program_id(0)
    partitions = tl.arange(0, PARTITION_COUNT_POW2)
    partial_values = tl.load(
        partial_values_ptr + row * PARTITION_COUNT_POW2 + partitions,
        mask=partitions < PARTITION_COUNT,
        other=-float("inf"),
    )
    global_max = tl.max(partial_values, axis=0)
    selected_partition = tl.min(
        tl.where(
            partial_values == global_max, partitions, PARTITION_COUNT_POW2
        )
    )
    row_base = logits_ptr + row * stride_logits_batch
    partition_base = selected_partition * BLOCK_VOCAB
    selected_index = tl.full((), 2147483647, tl.int32)
    for half in tl.static_range(2):
        columns = partition_base + half * HALF_VOCAB + tl.arange(0, HALF_VOCAB)
        logits = tl.load(
            row_base + columns,
            mask=columns < VOCAB_SIZE,
            other=-float("inf"),
        ).to(tl.float32)
        candidate = tl.min(tl.where(logits == global_max, columns, 2147483647))
        selected_index = tl.minimum(selected_index, candidate)
    selected_index = selected_index.to(tl.int64)
    tl.store(topk_p_ptr + row, 1.0)
    tl.store(topk_index_ptr + row, selected_index)
    _write_positions_and_draft(
        row,
        selected_index,
        positions_ptr,
        draft_tokens_ptr,
        out_positions_ptr,
        out_draft_tokens_ptr,
        stride_positions,
        stride_draft_batch,
        stride_draft_column,
        stride_out_draft_batch,
        stride_out_draft_column,
        DRAFT_SIZE,
        BLOCK_DRAFT,
        DRAFT_TOKEN_COLUMN,
        HAS_DRAFT_TOKENS,
    )


def chunk_topk1_outputs(
    next_token_logits, positions, draft_tokens, draft_token_column
):
    batch_size, vocab_size = next_token_logits.shape
    topk_p = torch.empty(
        (batch_size, 1),
        dtype=torch.float32,
        device=next_token_logits.device,
    )
    integer_outputs = torch.empty(
        (2, batch_size),
        dtype=torch.int64,
        device=next_token_logits.device,
    )
    topk_index = integer_outputs[0].view(batch_size, 1)
    out_positions = integer_outputs[1]
    positions_ptr = positions
    topk_index_ptr = topk_index
    out_positions_ptr = out_positions
    stride_positions = positions.stride(0)
    if _INT64_STORAGE_IS_INT32:
        positions_ptr = positions.view(torch.int32).reshape(-1)
        integer_kernel_storage = integer_outputs.view(torch.int32).reshape(-1)
        topk_index_ptr = integer_kernel_storage[:batch_size]
        out_positions_ptr = integer_kernel_storage[batch_size : 2 * batch_size]
        stride_positions = 1

    has_draft_tokens = draft_tokens is not None
    if has_draft_tokens:
        draft_size = draft_tokens.shape[1]
        normalized_column = draft_token_column
        if normalized_column < 0:
            normalized_column += draft_size
        out_draft_tokens = torch.empty_like(draft_tokens)
        if _INT64_STORAGE_IS_INT32 and draft_tokens.dtype == torch.int64:
            draft_tokens_ptr = draft_tokens.view(torch.int32).reshape(-1)
            out_draft_tokens_ptr = out_draft_tokens.view(torch.int32).reshape(
                -1
            )
            stride_draft_batch = draft_size
            stride_draft_column = 1
            stride_out_draft_batch = draft_size
            stride_out_draft_column = 1
        else:
            draft_tokens_ptr = draft_tokens
            out_draft_tokens_ptr = out_draft_tokens
            stride_draft_batch = draft_tokens.stride(0)
            stride_draft_column = draft_tokens.stride(1)
            stride_out_draft_batch = out_draft_tokens.stride(0)
            stride_out_draft_column = out_draft_tokens.stride(1)
        block_draft = triton.next_power_of_2(draft_size)
    else:
        draft_size = 0
        normalized_column = 0
        out_draft_tokens = None
        draft_tokens_ptr = positions_ptr
        out_draft_tokens_ptr = out_positions_ptr
        stride_draft_batch = 0
        stride_draft_column = 0
        stride_out_draft_batch = 0
        stride_out_draft_column = 0
        block_draft = 1

    output_args = (
        positions_ptr,
        draft_tokens_ptr,
        topk_p,
        topk_index_ptr,
        out_positions_ptr,
        out_draft_tokens_ptr,
        stride_positions,
        stride_draft_batch,
        stride_draft_column,
        stride_out_draft_batch,
        stride_out_draft_column,
    )
    output_meta = {
        "DRAFT_SIZE": draft_size,
        "BLOCK_DRAFT": block_draft,
        "DRAFT_TOKEN_COLUMN": normalized_column,
        "HAS_DRAFT_TOKENS": has_draft_tokens,
    }
    return (
        topk_p,
        topk_index,
        out_positions,
        out_draft_tokens,
        output_args,
        output_meta,
        batch_size,
        vocab_size,
    )


def draft_topk1(
    next_token_logits,
    positions,
    draft_tokens=None,
    draft_token_column=0,
):
    (
        topk_p,
        topk_index,
        out_positions,
        out_draft_tokens,
        output_args,
        output_meta,
        batch_size,
        vocab_size,
    ) = chunk_topk1_outputs(
        next_token_logits,
        positions,
        draft_tokens,
        draft_token_column,
    )
    has_draft_tokens = draft_tokens is not None

    if vocab_size <= _PARTITION_SIZE:
        block_vocab = triton.next_power_of_2(vocab_size)
        # The direct kernels index logits with lane offsets against a row
        # base pointer, which requires stride(1) == 1.
        if next_token_logits.stride(1) != 1:
            next_token_logits = next_token_logits.contiguous()
        if has_draft_tokens:
            draft_meta = {
                "DRAFT_SIZE": output_meta["DRAFT_SIZE"],
                "BLOCK_DRAFT": output_meta["BLOCK_DRAFT"],
                "DRAFT_TOKEN_COLUMN": output_meta["DRAFT_TOKEN_COLUMN"],
            }
            _draft_topk1_direct_draft_kernel[(batch_size,)](
                next_token_logits,
                *output_args[0:6],
                next_token_logits.stride(0),
                *output_args[6:11],
                VOCAB_SIZE=vocab_size,
                BLOCK_VOCAB=block_vocab,
                **draft_meta,
                num_warps=8,
                num_stages=1,
            )
        else:
            topk_p.fill_(1.0)
            _draft_topk1_direct_kernel[(batch_size,)](
                next_token_logits,
                topk_index,
                positions,
                out_positions,
                next_token_logits.stride(0),
                positions.stride(0),
                VOCAB_SIZE=vocab_size,
                BLOCK_VOCAB=block_vocab,
                num_warps=8,
                num_stages=1,
            )
    else:
        # The partition kernels index logits with lane offsets against a
        # row base pointer, which requires stride(1) == 1.
        if next_token_logits.stride(1) != 1:
            next_token_logits = next_token_logits.contiguous()
        partition_count = triton.cdiv(vocab_size, _PARTITION_SIZE)
        partition_count_pow2 = triton.next_power_of_2(partition_count)
        # Padding slots are never read: the winner kernel masks its
        # partition load with other=-inf, so torch.empty is safe and avoids
        # an extra fill kernel that would count toward measured device time.
        partial_values = torch.empty(
            (batch_size, partition_count_pow2),
            dtype=torch.float32,
            device=next_token_logits.device,
        )
        _draft_topk1_partial_max_kernel[(batch_size, partition_count)](
            next_token_logits,
            partial_values,
            next_token_logits.stride(0),
            VOCAB_SIZE=vocab_size,
            PARTITION_COUNT_POW2=partition_count_pow2,
            BLOCK_VOCAB=_PARTITION_SIZE,
            num_warps=8,
            num_stages=1,
        )
        _draft_topk1_pick_winner_kernel[(batch_size,)](
            next_token_logits,
            partial_values,
            *output_args[0:6],
            next_token_logits.stride(0),
            *output_args[6:11],
            VOCAB_SIZE=vocab_size,
            PARTITION_COUNT=partition_count,
            PARTITION_COUNT_POW2=partition_count_pow2,
            BLOCK_VOCAB=_PARTITION_SIZE,
            HALF_VOCAB=_HALF_PARTITION_SIZE,
            **output_meta,
            num_warps=8,
            num_stages=1,
        )

    return topk_p, topk_index, out_positions, out_draft_tokens


__all__ = ["draft_topk1"]

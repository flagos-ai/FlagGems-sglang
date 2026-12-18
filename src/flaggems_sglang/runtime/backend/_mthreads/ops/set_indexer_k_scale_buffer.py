# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Store pre-quantized Indexer K rows and FP32 scales in paged MUSA storage."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_indexer_k_scale_words(
    page_buffer, loc, keys, scales, count,
    PAGE_SIZE: tl.constexpr, KEY_WORDS: tl.constexpr, ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, KEY_WORDS)
    valid = rows < count
    slot = tl.load(loc + rows, mask=valid, other=0)
    page_base = (slot // PAGE_SIZE) * PAGE_SIZE * (KEY_WORDS + 1)
    page_row = slot % PAGE_SIZE
    key_base = page_base + page_row * KEY_WORDS
    scale_offset = page_base + PAGE_SIZE * KEY_WORDS + page_row

    key_words = tl.load(
        keys + rows[:, None] * KEY_WORDS + columns[None, :],
        mask=valid[:, None], other=0,
    )
    scale_words = tl.load(scales + rows, mask=valid, other=0)
    tl.store(page_buffer + key_base[:, None] + columns[None, :], key_words,
             mask=valid[:, None])
    tl.store(page_buffer + scale_offset, scale_words, mask=valid)


def set_indexer_k_scale_buffer(buf, loc, index_k, index_k_scale, page_size):
    """Write valid slots in place, using 128 K bytes and one FP32 scale per slot.

    Each page stores the entire K region ahead of the scale region. The caller
    owns allocation, quantization, and the validity of the slot indices.
    """
    count = loc.numel()
    if count == 0:
        return

    key_words = index_k.shape[-1] // 4
    rows = 4
    with torch.musa.device(buf.device):
        _store_indexer_k_scale_words[(triton.cdiv(count, rows),)](
            buf.view(torch.int32), loc, index_k.view(torch.int32),
            index_k_scale.view(torch.int32), count, page_size, key_words, rows,
            num_warps=4,
        )


__all__ = ["set_indexer_k_scale_buffer"]

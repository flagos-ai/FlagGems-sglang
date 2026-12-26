"""Fused metadata update for Unlimited-OCR's page-64 segmented Decode Graph."""

import triton
import triton.language as tl


@triton.jit
def _ocr_rswa_replay_indices(
    pool, slots, lengths, prompts, prefix_pages, tail_tokens, prefix_lens, tail_lens,
    ROW_STRIDE: tl.constexpr, POOL_ROWS: tl.constexpr,
    PAGES: tl.constexpr, PAGE_BLOCK: tl.constexpr, WINDOW: tl.constexpr,
    TAIL: tl.constexpr, TAIL_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int32)
    slot = tl.where(slot < 0, slot + POOL_ROWS, slot)
    row_start = slot.to(tl.int64) * ROW_STRIDE
    length = tl.maximum(tl.load(lengths + row), 0).to(tl.int32)
    prompt = tl.minimum(tl.load(prompts + slot), length).to(tl.int32)
    prefix_end = (prompt >> 6) << 6
    suffix = prompt - prefix_end
    recent_start = tl.maximum(prompt, length - WINDOW)
    tail_count = suffix + length - recent_start

    page = tl.arange(0, PAGE_BLOCK)
    offset = page * 64
    prefix = tl.load(pool + row_start + offset, (page < PAGES) & (offset < prefix_end), 0)
    tl.store(prefix_pages + row * PAGES + page, prefix >> 6, page < PAGES)

    tail = tl.arange(0, TAIL_BLOCK)
    position = tl.where(tail < suffix, prefix_end + tail, recent_start + tail - suffix)
    token = tl.load(pool + row_start + position, (tail < TAIL) & (tail < tail_count), 0)
    tl.store(tail_tokens + row * TAIL + tail, token, tail < TAIL)
    tl.store(prefix_lens + row, prefix_end)
    tl.store(tail_lens + row, tail_count)


def graph_buffers(metadata):
    return metadata.prefix_pages, metadata.tail_tokens, metadata.prefix_lens, metadata.tail_lens


def update_replay_indices(metadata, pool, slots, lengths, prompts):
    batch = slots.numel()
    if not batch:
        return
    pages = metadata.prefix_pages.shape[1]
    tail = metadata.tail_bound
    _ocr_rswa_replay_indices[(batch,)](
        pool, slots, lengths, prompts, *graph_buffers(metadata),
        pool.stride(0), pool.shape[0], pages, triton.next_power_of_2(pages),
        metadata.window, tail, triton.next_power_of_2(tail), num_warps=4,
    )

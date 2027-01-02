"""FlagGems MUSA kernel for in-place minimum-length stop-token penalties."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ocr_sparse_min_tokens_kernel(
    logits, stop_ids, minimum, generated, width, vocab,
    row_stride: tl.constexpr, token_stride: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.program_id(1) * block + tl.arange(0, block)
    active = tl.load(generated + row) < tl.load(minimum + row)
    token = tl.load(stop_ids + row * width + slot, (slot < width) & active, vocab)
    valid = (token >= 0) & (token < vocab)
    ptr = logits + row.to(tl.int64) * row_stride + token.to(tl.int64) * token_stride
    value = tl.load(ptr, valid, 0).to(tl.float32)
    # Addition preserves the baseline behavior for positive infinity and NaN.
    tl.store(ptr, value + (-float("inf")), valid)


def apply_sparse_min_tokens(logits, stop_ids, minimum, generated):
    rows, vocab = logits.shape
    width = stop_ids.shape[1]
    if rows == 0 or width == 0:
        return
    with torch.musa.device(logits.device):
        _ocr_sparse_min_tokens_kernel[(rows, triton.cdiv(width, 32))](
            logits, stop_ids, minimum, generated, width, vocab,
            *logits.stride(), 32, num_warps=1,
        )

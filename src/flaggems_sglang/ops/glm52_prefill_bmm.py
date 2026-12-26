# SPDX-License-Identifier: Apache-2.0
"""Strided BF16 MLA bmm with FP32 accumulation for GLM-5.2 Prefill."""

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime import torch_device_fn


@triton.jit
def glm52_prefill_bmm_kernel(
    a, b, out, rows: tl.constexpr, columns: tl.constexpr, inner: tl.constexpr,
    a_batch: tl.constexpr, a_row: tl.constexpr, a_col: tl.constexpr,
    b_batch: tl.constexpr, b_row: tl.constexpr, b_col: tl.constexpr,
):
    head = tl.program_id(2)
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 64)
    a_ptr = a + head * a_batch + row[:, None] * a_row + k[None, :] * a_col
    b_ptr = b + head * b_batch + k[:, None] * b_row + col[None, :] * b_col
    accum = tl.zeros((64, 64), dtype=tl.float32)
    for i in range(inner // 64):
        left = tl.load(a_ptr + i * 64 * a_col)
        right = tl.load(b_ptr + i * 64 * b_row)
        accum = tl.dot(left, right, acc=accum, allow_tf32=False)
    out_ptr = out + head * rows * columns + row[:, None] * columns + col[None, :]
    tl.store(out_ptr, accum)


def glm52_prefill_bmm(a, b):
    """Compute one of the aligned MLA shapes admitted by the GLM-5.2 adapter."""
    heads, rows, inner = a.shape
    columns = b.shape[2]
    with torch_device_fn.device(a.device):
        result = torch.empty((heads, rows, columns), dtype=a.dtype, device=a.device)
        glm52_prefill_bmm_kernel[(rows // 64, columns // 64, heads)](
            a, b, result, rows, columns, inner, *a.stride(), *b.stride(),
            num_warps=4, num_stages=2,
        )
    return result

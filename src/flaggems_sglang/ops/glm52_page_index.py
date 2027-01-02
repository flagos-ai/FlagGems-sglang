# SPDX-License-Identifier: Apache-2.0
"""Row gather for s5 request-to-token tables with a dynamic visible width."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=("cols",))
def glm52_page_index_kernel(table, ids, result, cols, ROWS: tl.constexpr,
                            STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    dest = tl.program_id(1)
    row = tl.load(ids + dest)
    row = tl.where(row < 0, row + ROWS, row)
    valid = (row >= 0) & (row < ROWS)
    tl.device_assert(valid, "GLM-5.2 page index out of bounds")
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(table + row.to(tl.int32) * STRIDE + col,
                     mask=valid & (col < cols), other=0)
    tl.store(result + dest * cols + col, values, mask=col < cols)


def page_index(table, ids):
    """Gather valid scheduler row IDs from a strided INT32 table on MUSA."""
    cols = table.shape[1]
    result = torch.empty((ids.numel(), cols), dtype=table.dtype, device=table.device)
    block = 512
    with torch.musa.device(table.device):
        glm52_page_index_kernel[(triton.cdiv(cols, block), ids.numel())](
            table, ids, result, cols, table.shape[0], table.stride(0), block, num_warps=4
        )
    return result

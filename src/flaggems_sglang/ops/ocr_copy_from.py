"""BF16 layout copies for the two measured SAM image encoder layouts."""

import triton
import triton.language as tl


@triton.jit
def ocr_op001_layout_transpose(source, destination, rows: tl.constexpr, cols: tl.constexpr,
                               block_rows: tl.constexpr, block_cols: tl.constexpr):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.program_id(1) * block_cols + tl.arange(0, block_cols)
    batch_offset = tl.program_id(2) * rows * cols
    valid = (row[:, None] < rows) & (col[None, :] < cols)
    values = tl.load(source + batch_offset + row[:, None] * cols + col[None, :],
                     mask=valid, other=0)
    tl.store(destination + batch_offset + col[:, None] * rows + row[None, :],
             tl.trans(values), mask=tl.trans(valid))


def sam_copy_from(source, destination, rows, cols):
    tile = 32
    grid = (triton.cdiv(rows, tile), triton.cdiv(cols, tile), source.size(0))
    ocr_op001_layout_transpose[grid](source, destination, rows, cols, tile, tile, num_warps=4)
    return destination

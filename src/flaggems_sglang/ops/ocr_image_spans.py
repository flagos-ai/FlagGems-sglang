"""Scatter the OCR visual rows into their existing image-token spans."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["source_start", "destination_start", "elements"])
def ocr_op039_scatter_image_span(source, destination, source_start, destination_start, elements,
                                BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < elements
    rows = tl.load(source + source_start + offset, mask=valid)
    tl.store(destination + destination_start + offset, rows, mask=valid)


def scatter_image_spans(destination, source, spans):
    hidden = destination.shape[1]
    block = 1024
    source_start = 0
    for start, stop in spans:
        elements = (stop - start) * hidden
        ocr_op039_scatter_image_span[(triton.cdiv(elements, block),)](
            source, destination, source_start, start * hidden, elements, block, num_warps=4
        )
        source_start += elements

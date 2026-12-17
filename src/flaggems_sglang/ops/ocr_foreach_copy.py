"""Move the five small Unlimited-OCR Decode Graph inputs in one launch."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["size"])
def ocr_op002_foreach_copy(
    dst0, dst1, dst2, dst3, dst4, src0, src1, src2, src3, src4, size,
):
    lane = tl.arange(0, 128)
    valid = lane < size
    tl.store(dst0 + lane, tl.load(src0 + lane, valid, 0), valid)
    tl.store(dst1 + lane, tl.load(src1 + lane, valid, 0), valid)
    tl.store(dst2 + lane, tl.load(src2 + lane, valid, 0), valid)
    tl.store(dst3 + lane, tl.load(src3 + lane, valid, 0), valid)
    tl.store(dst4 + lane, tl.load(src4 + lane, valid, 0), valid)


def copy_decode_fields(destinations, sources, size):
    ocr_op002_foreach_copy[(1,)](*destinations, *sources, size, num_warps=4)

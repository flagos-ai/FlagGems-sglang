# SPDX-License-Identifier: Apache-2.0
"""MUSA v2 FP8 rounding for GLM-5.2 groups of 128 in a 6144-wide row."""

import triton
import triton.language as tl


@triton.jit
def glm52_per_token_group_quant_fp8_musa_v2(
    x_ptr, q_ptr, scale_ptr, SCALE_ROW_STRIDE: tl.constexpr, SCALE_COL_STRIDE: tl.constexpr,
):
    groups = tl.program_id(0) * 4 + tl.arange(0, 4)
    elements = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(x_ptr + elements).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    # Derive the multiplier from amax to preserve v2 FP8 rounding.
    multiplier = 448.0 / amax
    scaled = tl.clamp(x * multiplier[:, None], -448.0, 448.0)
    tl.store(q_ptr + elements, scaled.to(q_ptr.dtype.element_ty))
    scale_offsets = (groups // 48) * SCALE_ROW_STRIDE + (groups % 48) * SCALE_COL_STRIDE
    tl.store(scale_ptr + scale_offsets, amax * (1.0 / 448.0))


def glm52_group_quant_v2(input, output_q, output_s):
    """Write v2 FP8 and FP32 scales in the layouts admitted by the adapter."""
    glm52_per_token_group_quant_fp8_musa_v2[(input.shape[0] * 12,)](
        input, output_q, output_s, *output_s.stride(), num_warps=4, num_stages=1,
    )

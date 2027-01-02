# SPDX-License-Identifier: Apache-2.0

"""Pack FP8 activations using the GLM-5.2 DeepEP ACE row map."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["output_rows"])
def glm52_ace_fp8_permute_kernel(
    out_tokens,
    in_tokens,
    out_scales,
    in_scales,
    row_map,
    out_ids,
    out_weights,
    in_ids,
    in_weights,
    output_rows,
    HIDDEN: tl.constexpr,
    SCALES: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    BLOCK_SCALES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    features = tl.arange(0, BLOCK_HIDDEN)
    groups = tl.arange(0, BLOCK_SCALES)
    routes = tl.arange(0, 8)

    payload = tl.load(in_tokens + token * HIDDEN + features, features < HIDDEN, 0)
    scales = tl.load(in_scales + token * SCALES + groups, groups < SCALES, 0)
    experts = tl.load(in_ids + token * 8 + routes)
    weights = tl.load(in_weights + token * 8 + routes)

    # The preceding ACE routing kernel marks the first Top-8 expert for each
    # destination rank. Every nonnegative row-map entry therefore corresponds
    # to one of these eight expert IDs.
    for route in tl.static_range(8):
        expert = tl.load(in_ids + token * 8 + route)
        valid_expert = (expert >= 0) & (expert < 256)
        duplicate = tl.sum(((routes < route) & (experts == expert)).to(tl.int32), 0) > 0
        destination = tl.load(row_map + token * 256 + expert, valid_expert, -1)
        if (destination >= 0) & (destination < output_rows) & ~duplicate:
            row = destination.to(tl.int64)
            tl.store(out_tokens + row * HIDDEN + features, payload, features < HIDDEN)
            tl.store(out_scales + row * SCALES + groups, scales, groups < SCALES)

            first_expert = expert // 32 * 32
            local = (experts >= first_expert) & (experts < first_expert + 32)
            tl.store(out_ids + row * 8 + routes, tl.where(local, experts - first_expert, -1))
            tl.store(out_weights + row * 8 + routes, tl.where(local, weights, 0))


def permute_fp8(
    out_tokens,
    in_tokens,
    out_scales,
    in_scales,
    row_map,
    out_ids,
    out_weights,
    in_ids,
    in_weights,
    *,
    num_warps=4,
):
    """Copy the activation and scale bits, and localize the output expert IDs.

    The caller owns the buffers, and supplies contiguous FP8-byte and int32
    views for activations and for the FP32 scales and routing weights.
    """
    tokens, hidden = in_tokens.shape
    scales = in_scales.shape[1]
    return glm52_ace_fp8_permute_kernel[(tokens,)](
        out_tokens,
        in_tokens,
        out_scales,
        in_scales,
        row_map,
        out_ids,
        out_weights,
        in_ids,
        in_weights,
        out_tokens.shape[0],
        hidden,
        scales,
        triton.next_power_of_2(hidden),
        triton.next_power_of_2(scales),
        num_warps=num_warps,
    )

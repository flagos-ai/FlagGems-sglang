# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(
    activation, weights, a_scales, b_scales, groups, route_weights, *, down
):
    """Independent expert-wise FP32 projection with BF16 route storage."""
    activation = activation.float() * a_scales.repeat_interleave(128, dim=1)
    routes, top_k = route_weights.shape
    width = weights.shape[1]
    output = torch.zeros(
        (routes * top_k, width), dtype=torch.bfloat16, device=activation.device
    )
    for expert, indices in enumerate(groups):
        if indices.numel() == 0:
            continue
        scale = (
            b_scales[expert]
            .repeat_interleave(128, 0)
            .repeat_interleave(128, 1)
        )
        weight = weights[expert].float() * scale
        rows = indices if down else indices // top_k
        values = activation.index_select(0, rows) @ weight.T
        if down:
            values *= route_weights.reshape(-1).index_select(0, indices)[
                :, None
            ]
        output.index_copy_(0, indices, values.bfloat16())
    return output

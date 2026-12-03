# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(x):
    rows, width = x.shape
    grouped = x.float().reshape(rows, width // 128, 128)
    abs_values = grouped.abs().masked_fill(grouped.isnan(), 0.0)
    bound = abs_values.amax(-1, keepdim=True).clamp_min(1e-10)
    quantized = (grouped * (torch.full_like(bound, 448.0) / bound)).clamp(
        -448.0, 448.0
    )
    scales = bound.squeeze(-1) * (1.0 / 448.0)
    encoded = quantized.reshape_as(x).to(torch.float8_e4m3fn)
    encoded.view(torch.uint8).masked_fill_(~x.isfinite(), 0x7F)
    return encoded, scales

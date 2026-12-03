# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

__all__ = ["per_token_group_quant_fp8_row_major"]


def per_token_group_quant_fp8_row_major(x):
    rows, width = x.shape
    grouped = x.float().reshape(rows, width // 128, 128)
    bound = grouped.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    quantized = (grouped * (448.0 / bound)).clamp(-448.0, 448.0)
    scales = bound.squeeze(-1) * (1.0 / 448.0)
    return quantized.reshape_as(x).to(torch.float8_e4m3fn), scales

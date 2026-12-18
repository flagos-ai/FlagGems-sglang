# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch correctness reference for the no-RoPE NSA cache layout."""

import torch


def _encode_e4m3fn(values):
    if values.device.type != "npu":
        return values.to(torch.float8_e4m3fn).view(torch.uint8)

    # 910B has no FP8 conversion. Round FP32 values to the E4M3FN
    # mantissa on-device and pack the exponent and sign into bytes.
    float_bits = values.view(torch.int32)
    sign_bit = (float_bits >> 24) & 0x80
    magnitude_bits = float_bits & 0x7FFFFFFF
    mantissa_shift = 23 - 3
    exponent_adjustment = (127 - 7) << 23
    tie_bit = (magnitude_bits >> mantissa_shift) & 1
    rounding_bias = (1 << (mantissa_shift - 1)) - 1
    normal_bits = (
        magnitude_bits - exponent_adjustment + rounding_bias + tie_bit
    ) >> mantissa_shift
    # At 2**14 an FP32 ULP equals one E4M3FN subnormal step (2**-9).
    subnormal_bits = (values.abs() + 2.0**14).view(torch.int32) & 0xFF
    magnitude = torch.where(
        values.abs() < 2.0**-6, subnormal_bits, normal_bits
    )
    return (sign_bit | magnitude).to(torch.uint8)


def reference(kv_buffer, loc, k_nope, k_rope):
    """Quantize four groups per token and scatter their bytes and scales."""
    token_count = loc.numel()
    if token_count == 0:
        return

    cache_locations = loc.to(torch.int64)
    key_groups = k_nope.float().reshape(token_count, 4, 128)
    scales = key_groups.abs().amax(dim=-1) / 448.0
    # A zero-scale group decodes to zeros independently of its FP8 bytes.
    safe_scales = torch.where(scales == 0, 1.0, scales)
    normalized_keys = (
        key_groups * safe_scales.reciprocal().unsqueeze(-1)
    ).clamp(-448.0, 448.0)
    normalized_keys = torch.nan_to_num(normalized_keys, nan=0.0)
    quantized_bytes = _encode_e4m3fn(normalized_keys).reshape(token_count, 512)
    cache_rows = torch.cat(
        (quantized_bytes, scales.contiguous().view(torch.uint8)), dim=-1
    )
    kv_buffer[:, 0, :].index_copy_(0, cache_locations, cache_rows)

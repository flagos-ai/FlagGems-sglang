# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

__all__ = ["per_token_group_quant_fp8_row_major"]


@triton.jit(do_not_specialize=["groups"])
def _quantize_groups(
    input, output, scales, groups, block_groups: tl.constexpr
):
    tile = tl.program_id(0)
    while tile * block_groups < groups:
        group = tile * block_groups + tl.arange(0, block_groups)
        channel = tl.arange(0, 128)
        offset = group[:, None] * 128 + channel[None, :]
        valid = group[:, None] < groups
        values = tl.load(input + offset, valid, other=0.0).to(tl.float32)
        is_nan = values != values
        magnitude = tl.where(is_nan, 0.0, tl.abs(values))
        absmax = tl.maximum(tl.max(magnitude, axis=1), 1.0e-10)
        # Match the native kernel's FP32 scale and independent reciprocal.
        scale = absmax * 0.0022321429569274187
        inverse = tl.div_rn(448.0, absmax)
        quantized = tl.clamp(values * inverse[:, None], -448.0, 448.0)
        # The MUSA native extension writes canonical E4M3 NaN for
        # both NaN inputs and Inf * 0 from an infinite group maximum.
        exceptional = is_nan | (magnitude == float("inf"))
        bits = quantized.to(output.dtype.element_ty).to(tl.uint8, bitcast=True)
        bytes_out = output.to(tl.pointer_type(tl.uint8))
        tl.store(bytes_out + offset, tl.where(exceptional, 0x7F, bits), valid)
        tl.store(scales + group, scale, group < groups)
        tile += tl.num_programs(0)


def per_token_group_quant_fp8_row_major(
    input, *, output_q=None, output_s=None, block_groups=32
):
    """Quantize contiguous BF16 rows to E4M3 with FP32 group-128 scales.

    The group maximum ignores NaNs. Infinity makes that group's scale
    infinite. NaN and infinity lanes emit the canonical E4M3 NaN byte.
    """
    if (
        input.ndim != 2
        or input.dtype != torch.bfloat16
        or not input.is_contiguous()
    ):
        raise ValueError("FP8 row quantization expects contiguous BF16 rows")
    rows, width = input.shape
    if not width or width % 128 or input.numel() > 2**31:
        raise ValueError("FP8 row quantization requires full groups of 128")
    if (
        block_groups <= 0
        or triton.next_power_of_2(block_groups) != block_groups
    ):
        raise ValueError("block_groups must be a positive power of two")
    groups = rows * (width // 128)
    scale_shape = (rows, width // 128)
    for output, shape, dtype in (
        (output_q, input.shape, torch.float8_e4m3fn),
        (output_s, scale_shape, torch.float32),
    ):
        if output is not None and (
            output.shape != shape
            or output.dtype != dtype
            or output.device != input.device
            or not output.is_contiguous()
        ):
            raise ValueError("Invalid FP8 quantization output buffer")
    tensors = [
        t for t in (input, output_q, output_s) if t is not None and t.numel()
    ]
    if len({t.untyped_storage().data_ptr() for t in tensors}) != len(tensors):
        raise ValueError("FP8 quantization input and outputs must not alias")
    if output_q is None:
        output_q = torch.empty_like(input, dtype=torch.float8_e4m3fn)
    if output_s is None:
        output_s = input.new_empty(scale_shape, dtype=torch.float32)
    if groups:
        grid = (min(240, triton.cdiv(groups, block_groups)),)
        _quantize_groups[grid](
            input,
            output_q,
            output_s,
            groups,
            block_groups,
            num_warps=8,
            num_stages=1,
        )
    return output_q, output_s

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""IEEE-style score normalization on MP31 with a compensated FP32 residual."""
import functools
import math
import struct

import triton
import triton.language as tl


def _uint32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@functools.lru_cache(maxsize=32)
def scale_args(head_dim):
    scale = struct.unpack("<f", struct.pack("<f", math.sqrt(head_dim)))[0]
    bits = _uint32_bits(scale)
    return (
        scale,
        1.0 / scale,
        (bits & 0x007FFFFF) | 0x00800000,
        (bits >> 23) - 127,
        _uint32_bits(scale * (2.0**-126)),
    )


@triton.jit
def _compensated_divide(x, SCALE: tl.constexpr, INVERSE: tl.constexpr):
    quotient = x * INVERSE
    residual = tl.fma(-quotient, SCALE, x)
    return tl.fma(residual, INVERSE, quotient)


@triton.jit
def normalize_scores(x, ARGS: tl.constexpr):
    scale: tl.constexpr = ARGS[0]
    inverse: tl.constexpr = ARGS[1]
    scale_mantissa: tl.constexpr = ARGS[2]
    scale_exponent: tl.constexpr = ARGS[3]
    subnormal_cutoff: tl.constexpr = ARGS[4]
    bits = x.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    tiny = (magnitude != 0) & (magnitude < 0x14000000)
    if tl.sum(tl.sum(tiny.to(tl.int32), axis=1), axis=0) != 0:
        # Lift low normal operands so both quotient and remainder round in the
        # normal range.
        adjusted = tl.where(tiny, x * 4294967296.0, x)
        q = _compensated_divide(adjusted, scale, inverse)
        q = tl.where(tiny, q * 2.3283064365386963e-10, q)
        subnormal = (magnitude != 0) & (magnitude < subnormal_cutoff)
        if tl.sum(tl.sum(subnormal.to(tl.int32), axis=1), axis=0) != 0:
            # Round directly in units of the smallest positive binary32 value.
            exponent = magnitude >> 23
            mantissa = (magnitude & 0x007FFFFF) | tl.where(
                exponent != 0, 0x00800000, 0
            )
            shifts = tl.where(
                subnormal, tl.maximum(exponent, 1) + 22 - scale_exponent, 0
            )
            dividend = mantissa.to(tl.uint64) << shifts
            floor = dividend // scale_mantissa
            twice = (dividend - floor * scale_mantissa) * 2
            up = (twice > scale_mantissa) | (
                (twice == scale_mantissa) & ((floor & 1) != 0)
            )
            sub = (floor + up.to(tl.uint64)).to(tl.uint32) | (
                bits & 0x80000000
            )
            q = tl.where(subnormal, sub.to(tl.float32, bitcast=True), q)
    else:
        q = _compensated_divide(x, scale, inverse)
    return tl.where((magnitude == 0) | (magnitude >= 0x7F800000), x, q)

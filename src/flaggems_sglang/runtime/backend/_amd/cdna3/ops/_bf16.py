# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""fp32-to-bf16 rounding for CDNA3 (gfx942) kernels whose floating-point
tensor inputs are all bf16 and whose scalar ``eps`` is not a NaN.

gfx942 has no fp32-to-bf16 convert instruction. Triton rounds to nearest even
in software and replaces every NaN with 0x7FFF, about five instructions an
element, enough to leave bf16-output norms bound by the vector ALU rather
than by memory. Adding the rounding bias and keeping the high half rounds
every value that is not a NaN the same way in about half the instructions.
A NaN whose low 16 bits are zero stays a NaN: its high half already carries
a nonzero fraction, and the bias cannot carry into it. Every NaN in a kernel
whose floating-point tensor inputs are all bf16 is such a NaN: bf16 values
widen with zero low bits, an operation that creates a NaN returns a quiet
NaN with zero low bits (0xFFC00000 on gfx942), and one that receives a NaN
passes its payload on. NaN outputs then keep that sign and payload instead
of becoming 0x7FFF. A non-canonical NaN ``eps`` (low 16 bits set) would
break that, so the callers also require ``eps == eps``. Kernels with an
fp16 or fp32 tensor input keep Triton's conversion.
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _biased(x):
    u = x.to(tl.uint32, bitcast=True)
    return u + 0x7FFF + ((u >> 16) & 1)


@triton.jit
def to_bf16(x):
    return (_biased(x) >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def round_to_bf16(x):
    """``to_bf16(x)`` widened back to fp32."""
    return (_biased(x) & 0xFFFF0000).to(tl.float32, bitcast=True)


@triton.jit
def fast_round(x):
    """``round_to_bf16(x)`` in two packed instructions, for a limited range.

    t = RN(65535 x) has its last place on the bf16 grid of x, so the exact
    difference 65536 x - t is x moved by the rounding error of t, to the
    nearest point of that grid; in a tie it has the parity of t, which is
    even. (At the bottom of a binade t lies on a grid twice as fine, where the
    nearest point is still the power of two.) On every fp32 x with
    2^-126 <= |x| < 2^112 this equals round_to_bf16. Below, it is off by less
    than 5e-41, and -0.0 becomes 0.0. Above, and for infinities, the result is
    an infinity or a NaN: a caller must find those, for example in a sum, and
    redo the work with round_to_bf16. NaNs stay NaNs.
    """
    return tl.math.fma(x, 65536.0, x * -65535.0)


@triton.jit
def fast_round_product(x, y):
    """``fast_round(x * y)`` for x and y that hold bf16 values.

    x * y, 65536 y and 65535 y are exact in fp32, and a program multiplies y
    only once for all the rows that share it.
    """
    return tl.math.fma(x, y * 65536.0, x * (y * -65535.0))


@triton.jit
def high_half(x):
    """The bf16 of an fp32 tensor that already holds bf16 values."""
    u = x.to(tl.uint32, bitcast=True) >> 16
    return u.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def sigmoid(s):
    """An fp32 sigmoid of bf16 values with the bf16 of tl.sigmoid's result.

    One hardware exponential and one hardware reciprocal instead of an
    exponential that covers subnormals and a full division: 5 instructions
    instead of about 20. The factor 9 / 32 keeps the reciprocal of every finite
    exponential a normal number, and with it the rounded results agree for all
    65536 values of s, which does not hold for every such factor.
    """
    e = libdevice.fast_expf(-s)
    return libdevice.fast_dividef(0.28125, tl.math.fma(e, 0.28125, 0.28125))

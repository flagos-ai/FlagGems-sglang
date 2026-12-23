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

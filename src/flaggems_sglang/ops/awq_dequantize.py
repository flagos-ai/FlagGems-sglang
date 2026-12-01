# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""awq_dequantize — Ascend-portable implementation.

The original generic kernels packed raw pointers into float64 carriers and
re-interpreted them in-kernel via ``to(tl.uint64).to(tl.pointer_type(...))``;
that pattern fails to compile on Ascend (bytecode parse error), as do the AMD
GCN inline-asm paths. This module delegates to the vendor backend kernels,
which take correctly-typed pointer parameters directly.
"""

from flaggems_sglang.runtime.backend._ascend.ops.awq_dequantize import (
    awq_dequantize,
)

__all__ = ["awq_dequantize"]

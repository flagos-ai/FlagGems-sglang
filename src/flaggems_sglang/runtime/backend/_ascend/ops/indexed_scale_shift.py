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

"""indexed_scale_shift -- Ascend vendor binding (thin delegation).

The optimized Triton kernel lives in the generic ops module
(:mod:`flaggems_sglang.ops.indexed_scale_shift`); this file re-exports it so
the OpRegistrar's vendor tier resolves to the same implementation for both
tests and benchmarks.
"""
from flaggems_sglang.ops.indexed_scale_shift import indexed_scale_shift

__all__ = ["indexed_scale_shift"]

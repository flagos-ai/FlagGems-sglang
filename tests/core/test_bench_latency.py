# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
import triton
import triton.language as tl

from benchmark.performance_utils import do_bench_latency
from flaggems_sglang.runtime import device

TILE = 4096
TILES = 256


@triton.jit
def _sum_kernel(x_ptr, out_ptr, TILE: tl.constexpr, PIN: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * TILE + tl.arange(0, TILE)
    if PIN:
        x = tl.load(x_ptr + cols, eviction_policy="evict_last")
    else:
        x = tl.load(x_ptr + cols)
    tl.store(out_ptr + pid, tl.sum(x))


@pytest.mark.skipif(
    device.vendor_name != "nvidia", reason="depends on NVIDIA's L2 cache"
)
def test_evict_last_does_not_keep_the_input_in_cache():
    """A hint that saves nothing on new data must not look faster."""
    x = torch.rand(TILE * TILES, device="cuda")  # 4 MB, fits in L2
    out = torch.empty(TILES, device="cuda")

    def latency(pin):
        return do_bench_latency(
            lambda: _sum_kernel[(TILES,)](x, out, TILE, pin, num_warps=8),
            warmup=100,
            rep=100,
        )

    ordinary = latency(pin=False)  # first, before anything is pinned
    assert latency(pin=True) > 0.6 * ordinary

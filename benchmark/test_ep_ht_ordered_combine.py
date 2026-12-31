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

import flaggems_sglang
from flaggems_sglang.reference import get_reference

from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark

OP = "ep_ht_ordered_combine"


def _case_fn(shape, dtype):
    peers, rows, hidden = shape
    yield BenchmarkCasePlan(
        shape={"peer_partials": (peers, rows, hidden), "slots": (peers, rows)},
        params={"peers": peers},
        builder_args=shape,
    )


def _build_inputs(plan, dtype, device):
    peers, rows, hidden = plan.builder_args
    partials = torch.randn((peers, rows, hidden), dtype=dtype, device=device)
    # Each rank has a dense return slab, but only a subset of tokens routes to it.
    token = torch.arange(rows, dtype=torch.int32, device=device)
    peer = torch.arange(peers, dtype=torch.int32, device=device)[:, None]
    live = (token + peer) % 4 == 0
    slots = torch.where(live, token, -1)
    return partials, slots


@pytest.mark.skipif(flaggems_sglang.vendor_name != "mthreads", reason="MThreads operator")
def test_perf_ep_ht_ordered_combine():
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        dtypes=(torch.bfloat16,),
        shapes=[(8, 1024, 4096), (16, 2048, 6144)],
        more_shapes=[(16, 4096, 6144)],
        shape_desc="peers, rows, hidden",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

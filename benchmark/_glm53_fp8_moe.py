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

"""Common graph timing and route fixtures for the GLM-5.3 benchmarks."""

import torch

from flaggems_sglang.reference_candidate import reference_mode_enabled

from . import conftest
from .cases import BenchmarkCasePlan
from .op_benchmark import OpBenchmark, is_case_listing


class GraphBenchmark(OpBenchmark):
    """Capture either arm once; use the repository timing/reporting pipeline."""

    def _time_callable(self, fn, xs):
        stream = torch.musa.Stream()
        stream.wait_stream(torch.musa.current_stream())
        graph = torch.musa.MUSAGraph()
        with torch.musa.stream(stream):
            fn()
            stream.synchronize()
            with torch.musa.graph(
                graph, stream=stream, capture_error_mode="relaxed"
            ):
                captured_output = fn()
        torch.musa.current_stream().wait_stream(stream)
        latency = super()._time_callable(graph.replay, None)
        del captured_output
        return latency


def expert_routes(ids, n_experts, device):
    flat = ids.flatten().cpu()
    return tuple(
        (expert, route.to(device))
        for expert in range(n_experts)
        if (route := torch.where(flat == expert)[0]).numel()
    )


def bind_candidate():
    return not (
        reference_mode_enabled()
        or is_case_listing()
        or getattr(conftest.Config, "reference_only", False)
    )


def graph_benchmark(*args, **kwargs):
    # Reference-candidate mode verifies the standard eager call contract.
    cls = OpBenchmark if reference_mode_enabled() else GraphBenchmark
    return cls(*args, **kwargs)


def case_plan(shape, dtype):
    del dtype
    yield BenchmarkCasePlan(
        shape={"workload": tuple(shape)},
        params={"seed": 136},
        builder_args=(tuple(shape),),
    )

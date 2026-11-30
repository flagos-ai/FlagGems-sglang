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

"""Device-event timings for paired eager calls or fixed-shape Graph replay."""

import json
from math import ceil
from statistics import median

import torch


def measure(shape, arms, *, graph=False, metadata=None):
    warmup = 4
    repeats = 24
    original = list(arms.items())
    for _, call in original:
        for _ in range(warmup):
            call()
    torch.musa.synchronize()
    if graph:
        captured = {}
        outputs = {}
        for name, call in original:
            candidate_graph = torch.musa.MUSAGraph()
            with torch.musa.graph(
                candidate_graph, capture_error_mode="relaxed"
            ):
                outputs[name] = call()
            captured[name] = candidate_graph.replay
        arms = captured
    calls = list(arms.items())
    samples = {name: [] for name in arms}
    start = torch.musa.Event(enable_timing=True)
    stop = torch.musa.Event(enable_timing=True)
    for trial in range(repeats):
        for name, call in calls if trial % 2 == 0 else reversed(calls):
            start.record()
            call()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop))
    for name, values in samples.items():
        print(
            json.dumps(
                {
                    "shape": shape,
                    "arm": name,
                    "graph": graph,
                    "samples": len(values),
                    "p50_ms": median(values),
                    "p95_ms": sorted(values)[ceil(len(values) * 0.95) - 1],
                    **(metadata or {}),
                }
            )
        )

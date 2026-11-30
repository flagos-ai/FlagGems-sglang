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

HIDDEN = 4096
INNER = 2048
EXPERTS = 36
TOP_K = 8
GROUP = 128
FP8 = torch.float8_e4m3fn


def musa_ops(*names):
    if flaggems_sglang.vendor_name != "mthreads":
        pytest.skip("Requires the MUSA operator backend")
    if "S5000" not in torch.musa.get_device_name():
        pytest.skip("Requires MTT S5000")
    operators = [flaggems_sglang.get_op(name) for name in names]
    for name, op in zip(names, operators):
        assert op is not None, name
        assert op.__module__.startswith(
            "flaggems_sglang.runtime.backend._mthreads.ops."
        )
    return operators


def sparse_projection(width, device):
    weight = torch.empty((EXPERTS, HIDDEN, width), dtype=FP8, device=device)
    bits = weight.view(torch.uint8)
    bits.zero_()
    bits[..., 0].fill_(56)  # E4M3 encoding of 1
    expert_scale = (torch.arange(EXPERTS) % 4 + 1).float() * 0.125
    scale = (
        expert_scale[:, None, None]
        .expand(EXPERTS, HIDDEN // GROUP, width // GROUP)
        .contiguous()
        .to(device)
    )
    return weight, scale, expert_scale


def routing(rows, *, shift=0):
    row = torch.arange(rows, dtype=torch.int32)[:, None]
    slot = torch.arange(TOP_K, dtype=torch.int32)[None, :]
    combined = (row * 7 + slot * 11) % (EXPERTS * 2)
    ids = torch.where(combined < EXPERTS, (combined + shift) % EXPERTS, -1)
    weights = ((slot + 1).float() / 64).expand(rows, TOP_K).contiguous()
    return ids, weights


def replay_with_updates(forward, update_and_check, *, replays=2):
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    graph = torch.musa.MUSAGraph()
    with torch.musa.stream(stream):
        forward()
        stream.synchronize()
        with torch.musa.graph(
            graph, stream=stream, capture_error_mode="relaxed"
        ):
            output = forward()
        for step in range(replays):
            update_and_check(step, graph, output)
    torch.musa.current_stream().wait_stream(stream)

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

"""KDA, GDN and Mamba2 scatters after target verify in SGLang 0.5.12.

KDA convolution scatter is shared with ReplaySSM; the normal path also
scatters the temporal state. Traffic is synthetic.
"""

from typing import NamedTuple, Optional

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.fused_mamba_state_scatter_with_mask import (
    fused_mamba_state_scatter_with_mask as generic_scatter,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

TRACK_INTERVAL = 256
SEED = 9


class StateLayout(NamedTuple):
    backend: str
    layers: int
    heads: int
    head_dim: int
    groups: int


# Unsharded mamba2_cache_params, PP=1, no attention CP or DP. All selected
# layouts have state size 128 and a four-tap convolution.
_KDA_34L = StateLayout("kda", 34, 64, 128, 64)
_GDN_36L = StateLayout("gdn", 36, 32, 128, 16)
_GDN_30L = StateLayout("gdn", 30, 32, 128, 16)
_KDA_20L = StateLayout("kda", 20, 32, 128, 32)
_MAMBA2_23L = StateLayout("mamba2", 23, 64, 64, 8)


class ScatterCase(NamedTuple):
    tp: int
    spec_capacity: int
    draft: int
    batch: int
    tracked: Optional[int] = None  # None = commit, 0 = fully masked track
    worker: str = "eagle_v2"
    radix_cache: bool = True
    layout: StateLayout = _KDA_34L
    slot_order: str = "fresh_pool"
    max_mamba_cache_size: Optional[int] = None

    @property
    def track_buffers(self):
        if not self.radix_cache:
            return 0
        return 2 if self.worker == "eagle_v2" else 1

    @property
    def cache_capacity(self):
        if self.max_mamba_cache_size is not None:
            return self.max_mamba_cache_size
        # Otherwise use the minimum pool supporting this request limit under
        # the cache ratio calculation before padding.
        ratio = 3 + self.track_buffers if self.radix_cache else 1
        return self.spec_capacity * ratio

    @property
    def slot_dtype(self):
        return torch.int32 if self.tracked is None else torch.int64

    @property
    def step_dtype(self):
        return torch.int32 if self.worker == "eagle_v2" else torch.int64


def _eagle_v1_gdn(tp, cache, spec, batch, draft, tracked, order):
    # Retain the int64-step workloads via the non-overlap worker.
    # The two tracking cases need 4 * 16 slots with extra_buffer enabled.
    return ScatterCase(
        tp,
        spec,
        draft,
        batch,
        tracked,
        worker="eagle_v1",
        radix_cache=tracked is not None,
        layout=_GDN_36L,
        slot_order=order,
        max_mamba_cache_size=cache,
    )


# SGLang's automatic EAGLE settings (3 steps, top-k 1, 4 tokens, 48 requests)
# and the 5-step MTP recipe (TP4, 5 steps, top-k 1, 6 tokens, 16 requests).
SHAPES = [
    ScatterCase(8, 48, 4, 1),
    ScatterCase(8, 48, 4, 1, 0),
    _eagle_v1_gdn(8, 48, 16, 1, 4, None, "sequential"),
    _eagle_v1_gdn(8, 48, 16, 16, 4, None, "scattered"),
    _eagle_v1_gdn(8, 64, 16, 16, 4, 2, "scattered"),
    ScatterCase(4, 16, 4, 16, layout=_GDN_30L),
    ScatterCase(8, 16, 4, 16, layout=_KDA_20L, radix_cache=False),
    ScatterCase(8, 16, 4, 16, layout=_MAMBA2_23L, radix_cache=False),
    ScatterCase(8, 48, 4, 8),
    ScatterCase(4, 16, 6, 1),
    _eagle_v1_gdn(8, 64, 16, 16, 4, 0, "scattered"),
    _eagle_v1_gdn(8, 48, 16, 16, 4, None, "sequential"),
    _eagle_v1_gdn(1, 4, 1, 1, 4, None, "sequential"),
    _eagle_v1_gdn(4, 24, 8, 8, 8, None, "scattered"),
    ScatterCase(4, 16, 4, 16, 0, layout=_GDN_30L),
    ScatterCase(4, 16, 4, 16, 1, layout=_GDN_30L),
    ScatterCase(8, 16, 4, 1, layout=_KDA_20L, radix_cache=False),
    ScatterCase(8, 16, 4, 1, layout=_MAMBA2_23L, radix_cache=False),
]


def _pool_shapes(case, dtype):
    layout = case.layout
    if dtype == torch.float32:
        state = (layout.heads // case.tp, layout.head_dim, 128)
    else:
        # KDA layouts pack channels after the convolution window axis.
        channels = (
            layout.heads * layout.head_dim + 2 * layout.groups * 128
        ) // case.tp
        state = (3, channels) if layout.backend == "kda" else (channels, 3)
    return {
        "dst": (layout.layers, case.cache_capacity + 1, *state),
        "src": (layout.layers, case.spec_capacity + 1, case.draft, *state),
        "dst_indices_raw": (case.batch,),
        "step_indices_raw": (case.batch,),
    }


def _case_fn(shape, cur_dtype):
    case = ScatterCase(*shape)
    layout = case.layout
    commit = case.tracked is None
    yield BenchmarkCasePlan(
        shape=_pool_shapes(case, cur_dtype),
        params={
            "configuration": shape,
            "linear_backend": layout.backend,
            "workload_commit": "bc3ca56c50b1755d5fafa6edee7ce55b6c5a1eb5",
            "synthetic_traffic": True,
            "state": "temporal" if cur_dtype == torch.float32 else "conv",
            "used_with_replayssm": (
                layout.backend == "kda" and cur_dtype == torch.bfloat16
            ),
            "call": "verify_commit" if commit else "prefix_track",
            "worker": case.worker,
            "radix_cache": case.radix_cache,
            "tp": case.tp,
            "num_linear_layers": layout.layers,
            "cache_capacity": case.cache_capacity,
            "spec_capacity": case.spec_capacity,
            "batch": case.batch,
            "draft_tokens": case.draft,
            "active_requests": case.batch if commit else case.tracked,
            "slot_order": case.slot_order,
            "track_interval": TRACK_INTERVAL if case.radix_cache else None,
            "dst_index_dtype": str(case.slot_dtype).removeprefix("torch."),
            "step_index_dtype": str(case.step_dtype).removeprefix("torch."),
            "seed": SEED,
        },
        builder_args=(shape,),
    )


def _indices(case):
    # HybridReqToTokenPool.alloc reserves slot 0 and takes the live state
    # followed by any ping-pong buffers from the same free list.
    rng = torch.Generator().manual_seed(SEED)
    positions = torch.arange(case.batch) * (1 + case.track_buffers)
    if case.tracked is not None:
        positions += 1  # first tracking buffer
    if case.slot_order == "scattered":
        # MambaPool.free appends released slots in their return order.
        free_order = torch.randperm(case.cache_capacity, generator=rng)
        positions = free_order[positions]
    slots = (positions + 1).to(case.slot_dtype)
    # EAGLE top-k 1 includes the bonus token even on a rejected first draft.
    accepted = torch.randint(
        1, case.draft + 1, (case.batch,), dtype=case.step_dtype, generator=rng
    )
    if case.tracked is None:
        return slots, accepted - 1

    # Construct distances to the next interval boundary so exactly
    # 'tracked' accepted prefixes cross it.
    distance = torch.randint(
        case.draft + 1,
        TRACK_INTERVAL + 1,
        (case.batch,),
        dtype=case.step_dtype,
        generator=rng,
    )
    crossing = torch.randperm(case.batch, generator=rng)[: case.tracked]
    distance[crossing] = 1 + (
        torch.rand(case.tracked, generator=rng) * accepted[crossing]
    ).to(case.step_dtype)
    return slots, torch.where(distance <= accepted, distance - 1, -1)


def _input_fn(shape, cur_dtype, device):
    case = ScatterCase(*shape)
    sizes = _pool_shapes(case, cur_dtype)
    slots, steps = _indices(case)
    state_rng = torch.Generator(device=device).manual_seed(SEED)
    yield (
        torch.zeros(sizes["dst"], dtype=cur_dtype, device=device),
        torch.randn(
            sizes["src"], dtype=cur_dtype, device=device, generator=state_rng
        ),
        slots.to(device),
        steps.to(device),
    )


@pytest.mark.fused_mamba_state_scatter_with_mask
def test_perf_fused_mamba_state_scatter_with_mask():
    op = "fused_mamba_state_scatter_with_mask"
    bench = OpBenchmark(
        op_name=op,
        torch_op=generic_scatter,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.float32, torch.bfloat16],
        shapes=SHAPES,
        shape_desc=(
            "TP, spec capacity, draft, batch, tracked, worker, radix cache, "
            "state layout, slot order, max mamba cache size"
        ),
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

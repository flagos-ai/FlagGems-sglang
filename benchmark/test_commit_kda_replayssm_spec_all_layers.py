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

from __future__ import annotations

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.commit_kda_replayssm_spec_all_layers import (
    commit_kda_replayssm_spec_all_layers as original,
)
from flaggems_sglang.reference_candidate import reference_mode_enabled

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

OP_NAME = "commit_kda_replayssm_spec_all_layers"
_ORIG_OP_BENCHMARK = OpBenchmark


class _IsolatedStateBenchmark(OpBenchmark):
    """Restore the input state after timing each implementation."""

    def get_latency(self, op, *args, **kwargs):
        state = kwargs.get("checkpoint_state")
        if state is None:
            return super().get_latency(op, *args, **kwargs)
        saved = state.clone()
        try:
            return super().get_latency(op, *args, **kwargs)
        finally:
            state.copy_(saved)


# B, layers, slots, H, HV, K, V, ring size, raw K/V dtype, accepted lengths.
_CASES = {
    "M01": (1, 34, 2, 8, 8, 128, 128, 16, torch.bfloat16, [4]),
    "M02": (1, 1, 2, 8, 8, 128, 128, 16, torch.bfloat16, [2]),
    "M04": (16, 1, 17, 8, 8, 128, 128, 16, torch.bfloat16, [2] * 16),
    "M06": (1, 69, 2, 12, 12, 128, 128, 16, torch.bfloat16, [3]),
    "D01": (
        11,
        34,
        12,
        32,
        32,
        128,
        128,
        16,
        torch.bfloat16,
        [1, 3, 6] * 3 + [1, 3],
    ),
    "D02": (12, 34, 13, 32, 32, 128, 128, 16, torch.bfloat16, [1, 3, 6] * 4),
    "D11": (
        8,
        34,
        9,
        8,
        8,
        128,
        128,
        16,
        torch.bfloat16,
        [1, 3, 6, 2, 1, 5, 6, 4],
    ),
    "S12": (16, 1, 17, 4, 4, 64, 64, 16, torch.float32, [7] * 16),
    "S13": (64, 1, 65, 32, 32, 128, 128, 16, torch.float32, [7] * 64),
    "S14": (8, 1, 9, 2, 8, 128, 128, 16, torch.float32, [4] * 8),
    "S19": (
        16,
        1,
        17,
        4,
        4,
        64,
        64,
        16,
        torch.float32,
        [3, 2, 3, 1, 4, 1, 2, 3, 4, 1, 1, 1, 3, 4, 3, 3],
    ),
    "S20": (
        8,
        1,
        9,
        32,
        32,
        128,
        128,
        16,
        torch.float32,
        [3, 2, 3, 1, 4, 1, 2, 3],
    ),
    "S21": (
        8,
        1,
        9,
        2,
        8,
        128,
        128,
        16,
        torch.float32,
        [1, 2, 1, 1, 2, 1, 2, 1],
    ),
    "N01": (
        8,
        1,
        9,
        12,
        12,
        128,
        128,
        16,
        torch.bfloat16,
        [1, 2, 3, 4, 1, 2, 3, 4],
    ),
    "N02": (4, 1, 5, 12, 12, 128, 128, 16, torch.bfloat16, [1, 2, 3, 4]),
    "N03": (
        8,
        1,
        9,
        12,
        12,
        128,
        128,
        16,
        torch.bfloat16,
        [1, 2, 3, 4, 5, 6, 7, 8],
    ),
    "N04": (4, 1, 5, 4, 16, 128, 128, 16, torch.bfloat16, [1, 2, 3, 4]),
    "M03": (4, 1, 5, 8, 8, 128, 128, 16, torch.bfloat16, [2] * 4),
    "M05": (64, 1, 65, 8, 8, 128, 128, 16, torch.bfloat16, [2] * 64),
    "G01": (1, 2, 3, 1, 1, 32, 32, 2, torch.float32, [2]),
    "S01": (3, 3, 6, 4, 4, 64, 64, 16, torch.bfloat16, [0, 8, 16]),
    "S02": (3, 2, 5, 2, 8, 128, 128, 16, torch.bfloat16, [0, 8, 16]),
    "S03": (3, 4, 7, 3, 6, 96, 80, 16, torch.bfloat16, [0, 8, 16]),
    "S04": (3, 2, 4, 4, 4, 64, 64, 16, torch.bfloat16, [0, 8, 16]),
    "S05": (3, 1, 4, 4, 4, 64, 64, 8, torch.bfloat16, [0, 4, 8]),
    "S15": (4, 1, 5, 3, 6, 96, 80, 16, torch.float32, [3, 3, 3, 3]),
    "S16": (1, 1, 2, 4, 4, 64, 64, 16, torch.float32, [1]),
    "S17": (3, 1, 4, 4, 4, 64, 64, 16, torch.float32, [6, 6, 6]),
    "S18": (3, 1, 4, 4, 4, 64, 64, 16, torch.float32, [6, 6, 6]),
    "S22": (
        8,
        1,
        9,
        4,
        4,
        64,
        64,
        16,
        torch.float32,
        [1, 8, 6, 1, 7, 4, 3, 4],
    ),
    "A01": (1, 1, 2, 8, 8, 128, 128, 6, torch.bfloat16, [1]),
    "A02": (1, 1, 2, 8, 8, 128, 128, 6, torch.bfloat16, [3]),
    "A03": (1, 1, 2, 8, 8, 128, 128, 6, torch.bfloat16, [6]),
    "A06": (3, 1, 4, 2, 2, 7, 5, 3, torch.bfloat16, [2, 1, 0]),
    "A07": (3, 1, 4, 2, 2, 7, 8, 3, torch.bfloat16, [2, 1, 0]),
    "A08": (3, 1, 4, 2, 2, 8, 5, 3, torch.bfloat16, [2, 1, 0]),
    "D03": (3, 2, 7, 2, 8, 128, 128, 16, torch.bfloat16, [1, 3, 16]),
    "D07": (2, 2, 16, 2, 4, 32, 24, 16, torch.bfloat16, [1, 2]),
    "D08": (2, 2, 5, 2, 4, 128, 128, 16, torch.bfloat16, [1, 4]),
    "D09": (3, 2, 7, 4, 4, 64, 64, 16, torch.bfloat16, [1, 3, 4]),
    "D10": (3, 3, 6, 2, 4, 128, 96, 16, torch.bfloat16, [2, 1, 4]),
}

SHAPES = [(case_id,) for case_id in _CASES]

_SEED = {
    "G01": 27,
    **dict.fromkeys(("A01", "A02", "A03"), 61566),
    **dict.fromkeys(("A06", "A07", "A08"), 83),
}
_LAST_PADDED = {"S01", "S02", "S03", "S04", "S05", "S22"}
_SLOTS = {
    **{case_id: [2, 1, -1] for case_id in ("A06", "A07", "A08")},
    "D07": [0, 8],
    "D08": [1, 3],
    "D10": [0, 4, 2],
}
_TRACKING = {
    "G01": ([2], [0]),
    "S02": ([2, 3, 4], [-1, 7, 1]),
    "S04": ([1, 2, 3], [-1, 7, 1]),
    "D03": ([4, 5, 6], [0, 0, 15]),
    "D07": ([2, 10], [0, 1]),
    "D09": ([4, -1, 6], [2, 0, 3]),
}


def _state_slots(case_id):
    b = _CASES[case_id][0]
    if case_id in _LAST_PADDED:
        return [*range(1, b), -1]
    return _SLOTS.get(case_id, list(range(1, b + 1)))


def _metadata(values, device, strided):
    if strided:
        buffer = torch.zeros(2 * len(values), dtype=torch.int32, device=device)
        buffer[::2].copy_(torch.tensor(values, dtype=torch.int32))
        return buffer[::2]
    return torch.tensor(values, dtype=torch.int32, device=device)


def _smoke(device):
    gen = torch.Generator().manual_seed(_SEED["G01"])
    shape = (2, 3, 1, 2, 32)
    checkpoint = torch.randn((2, 3, 1, 32, 32), generator=gen) * 0.1
    rawk = torch.randn(shape, generator=gen)
    rawv = torch.randn(shape, generator=gen) * 0.1
    gate = -0.2 * torch.rand(shape, generator=gen)
    beta = 0.2 + 0.3 * torch.rand(shape[:-1], generator=gen)
    return dict(
        checkpoint_state=checkpoint.to(device),
        rawv_cache=rawv.to(device),
        rawk_cache=rawk.to(device),
        g_cache=gate.to(device),
        beta_cache=beta.to(device),
        ssm_state_indices=_metadata([1], device, False),
        accept_lens=_metadata([2], device, False),
        mamba_track_indices=_metadata([2], device, False),
        mamba_steps_to_track=_metadata([0], device, False),
    )


def _input_fn(shape, cur_dtype, device):
    (case_id,) = shape
    if case_id == "G01":
        yield (_smoke(device),)
        return
    _, layers, slots, h, hv, k, v, ring, dtype, accepted = _CASES[case_id]
    g = torch.Generator(device=device).manual_seed(_SEED.get(case_id, 0))

    def randn(shape, dtype=torch.float32):
        if case_id == "D10":
            backing = torch.randn(
                (shape[0] * 2, shape[1] * 2, *shape[2:]),
                generator=g,
                device=device,
                dtype=dtype,
            )
            return backing[::2, ::2]
        return torch.randn(shape, generator=g, device=device, dtype=dtype)

    checkpoint = randn((layers, slots, hv, v, k))
    if case_id not in ("S01", "S02", "S03", "S04", "S05"):
        checkpoint.mul_(0.1)
    rawv = randn((layers, slots, hv, ring, v), dtype)
    rawk = randn((layers, slots, h, ring, k), dtype)
    gate = randn((layers, slots, hv, ring, k))
    if case_id == "S18":
        gate.copy_(-torch.nn.functional.softplus(gate))
    else:
        gate.sigmoid_().mul_(-5.0)
    beta = randn((layers, slots, hv, ring)).sigmoid_()
    if case_id == "D08":
        norm = rawk.float().square().sum(-1, keepdim=True).add_(1e-6).rsqrt_()
        rawk.copy_(rawk.float() * norm)

    strided = case_id == "D07"
    window = dict(
        checkpoint_state=checkpoint,
        rawv_cache=rawv,
        rawk_cache=rawk,
        g_cache=gate,
        beta_cache=beta,
        ssm_state_indices=_metadata(_state_slots(case_id), device, strided),
        accept_lens=_metadata(accepted, device, strided),
        use_qk_l2norm_in_kernel=case_id != "D08",
    )
    if case_id in _TRACKING:
        targets, steps = _TRACKING[case_id]
        window["mamba_track_indices"] = _metadata(targets, device, strided)
        window["mamba_steps_to_track"] = _metadata(steps, device, strided)
    yield (window,)


def _case_fn(shape, cur_dtype):
    (case_id,) = shape
    b, layers, slots, h, hv, k, v, ring, dtype, accepted = _CASES[case_id]
    track_slots, track_steps = _TRACKING.get(case_id, (None, None))
    seed = _SEED.get(case_id, 0)
    yield BenchmarkCasePlan(
        shape={
            "checkpoint_state": (layers, slots, hv, v, k),
            "rawv_cache": (layers, slots, hv, ring, v),
            "rawk_cache": (layers, slots, h, ring, k),
            "g_cache": (layers, slots, hv, ring, k),
            "beta_cache": (layers, slots, hv, ring),
            "ssm_state_indices": (b,),
            "accept_lens": (b,),
            "mamba_track_indices": (b,) if track_slots is not None else None,
            "mamba_steps_to_track": (b,) if track_steps is not None else None,
        },
        params={
            "configuration": shape,
            "case": case_id,
            "seed": seed,
            "B": b,
            "layers": layers,
            "slots": slots,
            "H": h,
            "HV": hv,
            "K": k,
            "V": v,
            "ring": ring,
            "rawv_dtype": str(dtype).split(".")[-1],
            "rawk_dtype": str(dtype).split(".")[-1],
            "accept_lens": accepted,
            "ssm_state_indices": _state_slots(case_id),
            "mamba_track_indices": track_slots,
            "mamba_steps_to_track": track_steps,
            "use_qk_l2norm_in_kernel": case_id != "D08",
        },
        builder_args=(shape,),
    )


@pytest.mark.commit_kda_replayssm_spec_all_layers
def test_perf_commit_kda_replayssm_spec_all_layers():
    bench_cls = (
        OpBenchmark
        if reference_mode_enabled() or OpBenchmark is not _ORIG_OP_BENCHMARK
        else _IsolatedStateBenchmark
    )
    bench = bench_cls(
        op_name=OP_NAME,
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.float32],
        shapes=SHAPES,
        shape_desc="case ID",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

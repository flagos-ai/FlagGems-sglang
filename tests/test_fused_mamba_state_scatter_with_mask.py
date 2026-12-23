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

from functools import partial
from itertools import product

import pytest
import torch

import flaggems_sglang
from benchmark.test_fused_mamba_state_scatter_with_mask import (
    SHAPES,
    StateLayout,
    _case_fn,
    _indices,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_test_mode,
)

from . import conftest as cfg

OP = "fused_mamba_state_scatter_with_mask"
pytestmark = pytest.mark.fused_mamba_state_scatter_with_mask

# PP=1, attention TP=8 state dimensions keyed by unsharded StateLayout.
TP8_LAYOUTS = {
    StateLayout("kda", 34, 64, 128, 64): (34, (8, 128, 128), (3, 3072)),
    StateLayout("gdn", 36, 32, 128, 16): (36, (4, 128, 128), (1024, 3)),
    StateLayout("gdn", 30, 32, 128, 16): (30, (4, 128, 128), (1024, 3)),
    StateLayout("kda", 20, 32, 128, 32): (20, (4, 128, 128), (3, 1536)),
    StateLayout("mamba2", 23, 64, 64, 8): (23, (8, 64, 128), (768, 3)),
}

_SHAPE_SCENARIOS = (
    ("scalar-short-list", (2, 5, 4, 3), [4, 0], [0, 2]),
    (
        "bounds-and-block-tail",
        (3, 8, 6, 3, 5, 205),
        [4, -1, 7, 8, 1, 0, 5],
        [0, 1, -1, 2, 3, 2, 1],
    ),
    ("full-blocks", (1, 4, 4, 2, 32, 64), [2, 3, 1, 0], [1, 0, 0, 1]),
    ("all-masked", (2, 3, 2, 2, 3), [0, 3], [-1, 1]),
    ("empty-indices", (2, 3, 2, 1, 3), [], []),
    ("empty-requests", (2, 3, 0, 1, 3), [1], [0]),
    ("empty-draft", (2, 3, 2, 0, 3), [1], [0]),
    ("empty-cache", (2, 0, 2, 1, 3), [1], [0]),
    ("empty-layers", (0, 3, 2, 1, 3), [1], [0]),
    ("empty-state", (2, 3, 2, 1, 0), [1], [0]),
)

_DTYPE_COMBOS = (
    ("fp32-fp32-i32", torch.float32, torch.float32, torch.int32),
    ("fp32-bf16-i64", torch.float32, torch.bfloat16, torch.int64),
    ("fp16-fp16-i32", torch.float16, torch.float16, torch.int32),
)


def _strided_indices(values, dtype):
    # A nonzero offset and padding expose accidental unit-stride indexing.
    storage = torch.full((2 * len(values),), -1, dtype=dtype)
    storage[1::2] = torch.tensor(values, dtype=dtype)
    return storage.to(cfg.device)[1::2]


def _inplace_case(dst, src, slots, steps):
    reference_device = "cpu" if cfg.TO_CPU else dst.device
    expected_dst = dst.to(reference_device, copy=True)
    reference_inputs = dict(
        dst=expected_dst,
        src=src.to(reference_device),
        dst_indices_raw=slots.to(reference_device),
        step_indices_raw=steps.to(reference_device),
    )

    def check(actual, expected):
        assert actual is None and expected is None
        torch.testing.assert_close(
            dst.to(reference_device), expected_dst, atol=0, rtol=0
        )

    return dict(
        dst=dst,
        src=src,
        dst_indices_raw=slots,
        step_indices_raw=steps,
        reference_inputs=reference_inputs,
        check=check,
    )


def _run_case(case):
    check = case.pop("check")
    reference_inputs = case.pop("reference_inputs", case)
    reference = get_reference(OP)
    expected = reference(**reference_inputs)
    candidate = get_candidate(OP, reference=reference)
    check(candidate(**case), expected)


def _check_scatter(dst, src, slots, steps):
    _run_case(_inplace_case(dst, src, slots, steps))


def _scenario_case(shape, slots, steps, src_dtype, dst_dtype, index_dtype):
    layers, cache, requests, draft, *state = shape
    rng = torch.Generator().manual_seed(7)
    src = torch.randn(layers, requests, draft, *state, generator=rng)
    src = src.to(device=cfg.device, dtype=src_dtype)
    dst = torch.full(
        (layers, cache, *state), -37, device=cfg.device, dtype=dst_dtype
    )
    return _inplace_case(
        dst,
        src,
        _strided_indices(slots, index_dtype),
        _strided_indices(steps, index_dtype),
    )


def _scenario_factories():
    for (dtype_id, src_dtype, dst_dtype, index_dtype), (
        scenario_id,
        shape,
        slots,
        steps,
    ) in product(_DTYPE_COMBOS, _SHAPE_SCENARIOS):
        yield (
            f"{dtype_id}-{scenario_id}",
            partial(
                _scenario_case,
                shape,
                slots,
                steps,
                src_dtype,
                dst_dtype,
                index_dtype,
            ),
        )


_CASE_IDS, _CASE_FACTORIES = zip(*_scenario_factories())


@pytest.mark.parametrize(
    "case_idx", range(len(_CASE_FACTORIES)), ids=_CASE_IDS
)
def test_fused_mamba_state_scatter_with_mask(case_idx):
    _run_case(_CASE_FACTORIES[case_idx]())


def test_wide_indices_do_not_wrap():
    dst = torch.full((1, 4), -1, device=cfg.device)
    src = torch.arange(8, device=cfg.device).reshape(1, 4, 2)
    slots = _strided_indices([2**32, 1, -(2**32), 3], torch.int64)
    steps = _strided_indices([0, 2**32 + 1, 0, 1], torch.int64)
    _check_scatter(dst, src, slots, steps)


@pytest.mark.parametrize("enabled", [False, True])
def test_mamba_scatter_checks_inplace_destination(enabled, monkeypatch):
    monkeypatch.setattr(cfg, "device", "cpu")
    monkeypatch.setattr(flaggems_sglang, OP, lambda **kwargs: None)
    with reference_test_mode(enabled, OP) as state:
        if enabled:
            test_wide_indices_do_not_wrap()
            assert state.candidate_calls == state.reference_calls == 1
        else:
            # An in-place candidate that skips every write must fail.
            with pytest.raises(AssertionError):
                test_wide_indices_do_not_wrap()


def test_kda_prefix_tracking_with_masked_first_request():
    # One TP8 KDA layer, with EAGLE v2's int64 slots and int32 steps.
    # A speculative read at request 0, step -1 precedes the source pool.
    src = torch.ones((1, 17, 4, 8, 128, 128), device=cfg.device)
    dst = torch.zeros((1, 49, 8, 128, 128), device=cfg.device)
    slots = torch.arange(2, 49, 3, dtype=torch.int64, device=cfg.device)
    steps = torch.full((16,), -1, dtype=torch.int32, device=cfg.device)
    steps[7] = 2
    _check_scatter(dst, src, slots, steps)


def test_layout_coverage_and_eagle_v1_workloads():
    assert {case.layout for case in SHAPES} == set(TP8_LAYOUTS)
    assert len(set(SHAPES)) == len(SHAPES)
    eagle_v1_gdn = {
        (c.tp, c.batch, c.draft, c.tracked, c.slot_order)
        for c in SHAPES
        if c.layout == StateLayout("gdn", 36, 32, 128, 16)
    }
    assert {
        (8, 1, 4, None, "sequential"),
        (8, 16, 4, None, "scattered"),
        (8, 16, 4, 2, "scattered"),
        (8, 16, 4, 0, "scattered"),
        (8, 16, 4, None, "sequential"),
        (1, 1, 4, None, "sequential"),
        (4, 8, 8, None, "scattered"),
    } <= eagle_v1_gdn


@pytest.mark.parametrize("case", SHAPES)
def test_pool_layout_and_indices(case):
    assert 1 <= case.batch <= case.spec_capacity
    assert case.worker in ("eagle_v1", "eagle_v2")
    v2 = case.worker == "eagle_v2"
    tracking = case.tracked is not None
    if case.radix_cache:
        ratio, stride = (5, 3) if v2 else (4, 2)
    else:
        assert not tracking
        ratio, stride = 1, 1
    if case.layout.layers in (20, 23):
        assert not case.radix_cache
    capacity = case.max_mamba_cache_size or ratio * case.spec_capacity
    assert capacity >= ratio * case.spec_capacity

    slots, steps = _indices(case)
    assert slots.dtype == (torch.int64 if tracking else torch.int32)
    assert steps.dtype == (torch.int32 if v2 else torch.int64)
    assert slots.unique().numel() == case.batch
    assert torch.all((slots >= 1) & (slots <= capacity))
    if case.slot_order == "scattered":
        assert not torch.all(slots[1:] > slots[:-1])
        assert torch.equal(_indices(case)[0], slots)
    else:
        assert slots.tolist() == [
            1 + i * stride + int(tracking) for i in range(case.batch)
        ]
    assert slots.is_contiguous() and steps.is_contiguous()
    if tracking:
        live, committed = _indices(case._replace(tracked=None))
        assert not set(slots.tolist()).intersection(live.tolist())
        assert torch.all((steps == -1) | ((steps >= 0) & (steps <= committed)))
        assert (steps >= 0).sum().item() == case.tracked
    else:
        assert torch.all((steps >= 0) & (steps < case.draft))

    layers, (heads, h, k), (rows, cols) = TP8_LAYOUTS[case.layout]
    kda = rows == 3
    scale = 8 // case.tp
    conv = (rows, cols * scale) if kda else (rows * scale, cols)
    for dtype, state in (
        (torch.float32, (heads * scale, h, k)),
        (torch.bfloat16, conv),
    ):
        (plan,) = _case_fn(tuple(case), dtype)
        assert plan.shape == {
            "dst": (layers, capacity + 1, *state),
            "src": (layers, case.spec_capacity + 1, case.draft, *state),
            "dst_indices_raw": tuple(slots.shape),
            "step_indices_raw": tuple(steps.shape),
        }
        assert plan.params["active_requests"] == (steps >= 0).sum().item()
        assert plan.params["linear_backend"] == case.layout.backend
        assert "model" not in plan.params
        assert plan.params["slot_order"] == case.slot_order
        assert plan.params["used_with_replayssm"] == (
            kda and dtype == torch.bfloat16
        )
        assert getattr(torch, plan.params["dst_index_dtype"]) == slots.dtype
        assert getattr(torch, plan.params["step_index_dtype"]) == steps.dtype

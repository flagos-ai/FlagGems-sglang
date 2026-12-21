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

"""Correctness test for moe/moe_fused_mul_sum."""

from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)
from flaggems_sglang.utils.rng_utils import create_generator

# ---------------------------------------------------------------------------
# Tolerance helper (from kernel-comp-baseline/harness/correctness.py)
# ---------------------------------------------------------------------------

_TOLERANCES = {
    torch.float32: dict(atol=1e-4, rtol=1e-4),
    torch.bfloat16: dict(atol=1.5e-2, rtol=1.5e-2),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
}
_DEFAULT_TOLERANCE = dict(atol=1e-2, rtol=1e-2)


def assert_close(actual, expected, *, dtype=None, **overrides):
    tol = dict(
        _TOLERANCES.get(
            dtype if dtype is not None else expected.dtype, _DEFAULT_TOLERANCE
        )
    )
    tol.update(overrides)
    torch.testing.assert_close(
        actual.to(torch.float32) if actual.dtype.is_floating_point else actual,
        (
            expected.to(torch.float32)
            if expected.dtype.is_floating_point
            else expected
        ),
        **tol,
    )


# ---------------------------------------------------------------------------
# Cases (from kernel-comp-baseline/problems/moe/moe_fused_mul_sum/cases.py)
# ---------------------------------------------------------------------------


def _case(
    num_tokens,
    top_k,
    size,
    is_ep=False,
    use_expert_map=False,
    num_experts=8,
    routed_scaling_factor=None,
    dtype=torch.bfloat16,
    seed=0,
):
    g = create_generator(flaggems_sglang.device, seed=seed)
    # enflame rejects device generators; draw on CPU then move to device.
    rng_device = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    inputs = torch.randn(
        num_tokens,
        top_k,
        size,
        generator=g,
        device=rng_device,
        dtype=torch.float32,
    ).to(dtype)
    topk_weights = torch.rand(
        num_tokens,
        top_k,
        generator=g,
        device=rng_device,
        dtype=torch.float32,
    ).to(dtype)

    topk_ids = None
    expert_map = None
    if use_expert_map or is_ep:
        topk_ids = torch.randint(
            0,
            num_experts,
            (num_tokens, top_k),
            generator=g,
            device=rng_device,
            dtype=torch.int32,
        )
        if is_ep and not use_expert_map:
            # is_ep (no expert_map): the kernel checks `id_val >= 0` directly,
            # so -1 sentinels in topk_ids are a valid "already dropped" marker.
            drop = (
                torch.rand(
                    num_tokens,
                    top_k,
                    generator=g,
                    device=rng_device,
                )
                < 0.3
            )
            topk_ids = torch.where(
                drop, torch.full_like(topk_ids, -1), topk_ids
            )
    if use_expert_map:
        # has_expert_map path indexes `expert_map[topk_ids]` with no id_val>=0
        # guard, so topk_ids must stay valid (dropping is expressed entirely
        # via expert_map's own -1 entries, never via a -1 topk_id).
        expert_map = torch.arange(
            num_experts, device=flaggems_sglang.device, dtype=torch.int32
        )
        expert_map[num_experts // 2 :] = -1

    if flaggems_sglang.vendor_name == "enflame":
        inputs = inputs.to(flaggems_sglang.device)
        topk_weights = topk_weights.to(flaggems_sglang.device)
        if topk_ids is not None:
            topk_ids = topk_ids.to(flaggems_sglang.device)

    return dict(
        inputs=inputs,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        expert_map=expert_map,
        routed_scaling_factor=routed_scaling_factor,
        is_ep=is_ep,
        check=assert_close,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 2, 128),
    lambda: _case(37, 4, 256, routed_scaling_factor=2.5),
    lambda: _case(83, 6, 512, is_ep=True, num_experts=16),
    lambda: _case(64, 4, 256, use_expert_map=True, num_experts=16),
]
_CASE_FACTORIES += [
    (lambda m=m: _case(m, 8, 4096)) for m in (1, 8, 64, 512, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.moe_fused_mul_sum
def test_moe_fused_mul_sum(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("moe_fused_mul_sum")
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    # Reference
    expected = reference(**kwargs)

    # Operator under test
    try:
        candidate = get_candidate("moe_fused_mul_sum", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/moe_fused_mul_sum ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/moe_fused_mul_sum not yet implemented")
        return

    # Compare
    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        assert_close(actual, expected)
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if isinstance(e, torch.Tensor):
                assert_close(a, e)
    # Restore check for reuse
    if check is not None:
        case["check"] = check


@pytest.mark.moe_fused_mul_sum
@pytest.mark.skipif(
    flaggems_sglang.vendor_name != "metax"
    or not torch.cuda.is_available()
    or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 unmasked expert reduction",
)
@pytest.mark.parametrize(
    "mode",
    ["unmasked", "scaled", "ep", "map", "strided_weights", "fp32"],
)
def test_c588_weighted_expert_dispatch(mode):
    dtype = torch.float32 if mode == "fp32" else torch.bfloat16
    case = _case(
        17,
        8,
        4096,
        is_ep=mode == "ep",
        use_expert_map=mode == "map",
        routed_scaling_factor=0.75 if mode == "scaled" else None,
        dtype=dtype,
    )
    case.pop("check", None)
    weights = case["topk_weights"] - 0.5
    weights[:, 1] = 0
    if mode == "strided_weights":
        weights = weights.T.contiguous().T
    case["topk_weights"] = weights
    reference = get_reference("moe_fused_mul_sum")
    op = get_candidate("moe_fused_mul_sum", reference=reference)
    expected = reference(**case)
    if reference_mode_enabled():
        assert_close(op(**case), expected)
        return
    assert op.__module__.endswith("._metax.ops.moe_fused_mul_sum")
    backend = import_module(op.__module__)
    upstream = backend._generic(**case)
    with patch.object(backend, "_generic", wraps=backend._generic) as fallback:
        actual = op(**case)
    assert fallback.call_count == int(mode != "unmasked")
    torch.testing.assert_close(actual, upstream, atol=0, rtol=0)
    assert_close(actual, expected)

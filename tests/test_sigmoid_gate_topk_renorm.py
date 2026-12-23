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

"""Correctness test for moe/sigmoid_gate_topk_renorm."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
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
# Cases (from kernel-comp-baseline/problems/moe/sigmoid_gate_topk_renorm)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    a_rw, a_idx, a_sw = actual
    e_rw, e_idx, e_sw = expected
    assert_close(a_rw, e_rw, dtype=torch.bfloat16)
    assert_close(a_sw, e_sw, dtype=torch.bfloat16)
    assert torch.equal(a_idx, e_idx), "expert index mismatch"


def _case(
    m,
    n_routed,
    n_shared,
    k,
    route_scale=1.0,
    global_scale=1.0,
    dtype=torch.bfloat16,
    seed=0,
):
    device = flaggems_sglang.device
    g = create_generator(device, seed=seed)
    n = n_routed + n_shared
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device draws reject the CPU generator from create_generator.
        logits = (
            torch.randn(m, n, generator=g, device="cpu", dtype=torch.float32)
            .to(dtype)
            .to(device)
        )
        bias = 0.1 * torch.randn(
            n_routed, generator=g, device="cpu", dtype=torch.float32
        ).to(device)
    else:
        logits = torch.randn(
            m, n, generator=g, device=device, dtype=torch.float32
        ).to(dtype)
        bias = 0.1 * torch.randn(
            n_routed, generator=g, device=device, dtype=torch.float32
        )
    global_scale_t = torch.tensor(
        global_scale, device=device, dtype=torch.float32
    )

    return dict(
        logits=logits,
        k=k,
        n_shared_experts=n_shared,
        route_scale=route_scale,
        global_scale=global_scale_t,
        bias=bias,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 32, 1, 3),
    lambda: _case(37, 128, 3, 5, route_scale=1.5, global_scale=0.8),
    lambda: _case(83, 64, 1, 6, route_scale=2.0, global_scale=1.2),
    lambda: _case(9, 256, 4, 12, route_scale=1.0, global_scale=1.0),
]
_CASE_FACTORIES += [
    (lambda m=m: _case(m, 128, 3, 5, route_scale=1.5, global_scale=0.8))
    for m in (1, 8, 64, 512, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.sigmoid_gate_topk_renorm
def test_sigmoid_gate_topk_renorm(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("sigmoid_gate_topk_renorm")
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
        candidate = get_candidate(
            "sigmoid_gate_topk_renorm", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/sigmoid_gate_topk_renorm ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/sigmoid_gate_topk_renorm not yet implemented")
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

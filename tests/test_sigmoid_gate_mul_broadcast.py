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

"""Correctness test for elementwise/sigmoid_gate_mul_broadcast."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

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
# Cases (from kernel-comp-baseline/problems/elementwise/
# sigmoid_gate_mul_broadcast/cases.py)
# ---------------------------------------------------------------------------


def _rand(*shape, seed=0):
    enflame = flaggems_sglang.vendor_name == "enflame"
    # enflame rejects a CPU generator in device randn; draw on CPU then move.
    src = "cpu" if enflame else cfg.device
    g = create_generator(src, seed=seed)
    x = torch.randn(*shape, dtype=torch.float32, device=src, generator=g).to(
        torch.bfloat16
    )
    if enflame:
        x = x.to(cfg.device)
    return x


def _case(num_tokens, hidden, seed=0):
    return dict(
        x=_rand(num_tokens, hidden, seed=seed),
        gate=_rand(num_tokens, 1, seed=seed + 1),
        check=assert_close,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 1024),
    lambda: _case(29, 2048, seed=2),
    lambda: _case(256, 4096, seed=4),
    lambda: _case(4096, 1024, seed=6),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.sigmoid_gate_mul_broadcast
def test_sigmoid_gate_mul_broadcast(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("sigmoid_gate_mul_broadcast")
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
            "sigmoid_gate_mul_broadcast", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "elementwise/sigmoid_gate_mul_broadcast ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "elementwise/sigmoid_gate_mul_broadcast not yet implemented"
        )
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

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

"""Correctness test for moe/act_and_mul."""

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
# Cases (from kernel-comp-baseline/problems/moe/act_and_mul/cases.py)
# ---------------------------------------------------------------------------


def _x(m, hidden_size, dtype=torch.bfloat16, seed=0):
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn rejects a CPU generator for a device tensor; draw on CPU then move.
        g = create_generator("cpu", seed=seed)
        return (
            torch.randn(
                m,
                hidden_size,
                generator=g,
                device="cpu",
                dtype=torch.float32,
            )
            .to(flaggems_sglang.device)
            .to(dtype)
        )
    g = create_generator(flaggems_sglang.device, seed=seed)
    return torch.randn(
        m,
        hidden_size,
        generator=g,
        device=flaggems_sglang.device,
        dtype=torch.float32,
    ).to(dtype)


def _case(m, half_hidden, activation="silu", swiglu_limit=None):
    return dict(
        gateup_output=_x(m, half_hidden * 2),
        activation=activation,
        swiglu_limit=swiglu_limit,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 37, "silu"),
    lambda: _case(83, 1024, "gelu"),
    lambda: _case(7, 512, "silu", swiglu_limit=7.0),
    lambda: _case(256, 4096, "gelu", swiglu_limit=10.0),
]
_CASE_FACTORIES += [
    (lambda m=m: _case(m, 4096, "silu")) for m in (1, 8, 64, 512, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.act_and_mul
def test_act_and_mul(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("act_and_mul")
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
        candidate = get_candidate("act_and_mul", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/act_and_mul ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/act_and_mul not yet implemented")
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

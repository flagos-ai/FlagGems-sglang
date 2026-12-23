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

"""Correctness test for activation_norm/fused_dual_residual_rmsnorm."""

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
# Cases (from kernel-comp-baseline/problems/activation_norm/fused_dual_residual_rmsnorm/cases.py)
# ---------------------------------------------------------------------------


_EPS = 1e-6


def _case(bs, hidden, dtype=torch.bfloat16, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame create_generator yields a CPU generator: draw and move.
        x = (
            torch.randn(
                bs,
                hidden,
                dtype=torch.float32,
                device=g.device,
                generator=g,
            )
            .to(dtype)
            .to(flaggems_sglang.device)
        )
        residual = (
            torch.randn(
                bs,
                hidden,
                dtype=torch.float32,
                device=g.device,
                generator=g,
            )
            .to(dtype)
            .to(flaggems_sglang.device)
        )
        weight1 = (
            torch.randn(
                hidden, dtype=torch.float32, device=g.device, generator=g
            )
            .to(dtype)
            .to(flaggems_sglang.device)
        )
        weight2 = (
            torch.randn(
                hidden, dtype=torch.float32, device=g.device, generator=g
            )
            .to(dtype)
            .to(flaggems_sglang.device)
        )
    else:
        x = torch.randn(
            bs,
            hidden,
            dtype=torch.float32,
            device=flaggems_sglang.device,
            generator=g,
        ).to(dtype)
        residual = torch.randn(
            bs,
            hidden,
            dtype=torch.float32,
            device=flaggems_sglang.device,
            generator=g,
        ).to(dtype)
        weight1 = torch.randn(
            hidden,
            dtype=torch.float32,
            device=flaggems_sglang.device,
            generator=g,
        ).to(dtype)
        weight2 = torch.randn(
            hidden,
            dtype=torch.float32,
            device=flaggems_sglang.device,
            generator=g,
        ).to(dtype)
    return dict(
        x=x,
        residual=residual,
        weight1=weight1,
        weight2=weight2,
        eps=_EPS,
        check=_check,
    )


def _check(actual, expected):
    a_out, a_mid = actual
    e_out, e_mid = expected
    assert_close(a_out, e_out)
    assert_close(a_mid, e_mid)


_CASE_FACTORIES = [
    lambda: _case(7, 16),
    lambda: _case(83, 1024),
    lambda: _case(48, 3072),
    lambda: _case(1, 8192),
]
_CASE_FACTORIES += [
    (lambda bs=bs, h=h: _case(bs, h))
    for bs in (1, 8, 64, 512, 4096)
    for h in (1024, 4096, 8192)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.fused_dual_residual_rmsnorm
def test_fused_dual_residual_rmsnorm(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("fused_dual_residual_rmsnorm")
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
            "fused_dual_residual_rmsnorm", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "activation_norm/fused_dual_residual_rmsnorm ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "activation_norm/fused_dual_residual_rmsnorm not yet implemented"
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

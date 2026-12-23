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

"""Correctness test for fla/recompute_w_u."""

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
# Cases (from kernel-comp-baseline/problems/fla/recompute_w_u/cases.py)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    assert_close(actual[0], expected[0])
    assert_close(actual[1], expected[1])


def _case(b, t, h, hg, k_dim=128, v_dim=128, bt=64, seed=0):
    g = create_generator(cfg.device, seed=seed)
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else cfg.device

    def r(*shape, dtype=torch.bfloat16):
        x = torch.randn(*shape, device=src, generator=g).to(dtype)
        if src != cfg.device:
            x = x.to(cfg.device)
        return x

    return dict(
        k=r(b, t, hg, k_dim),
        v=r(b, t, h, v_dim),
        beta=r(b, t, h, dtype=torch.float32).sigmoid(),
        # g_cumsum is a non-positive cumulative log-decay; exp() is a gate.
        g_cumsum=-r(b, t, h, dtype=torch.float32).abs(),
        A=r(b, t, h, bt),
        cu_seqlens=None,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 64, 4, 4),
    lambda: _case(2, 128, 8, 4, seed=1),
    lambda: _case(1, 256, 16, 2, k_dim=64, v_dim=64, seed=2),
    lambda: _case(4, 64, 4, 1, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.recompute_w_u
def test_recompute_w_u(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("recompute_w_u")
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
        candidate = get_candidate("recompute_w_u", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("fla/recompute_w_u ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("fla/recompute_w_u not yet implemented")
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

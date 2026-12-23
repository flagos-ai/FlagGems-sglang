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

"""Correctness test for diffusion/rmsnorm_scale."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

# ---------------------------------------------------------------------------
# Tolerance helper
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
    equal_nan = tol.pop("equal_nan", True)
    torch.testing.assert_close(
        actual.to(torch.float32) if actual.dtype.is_floating_point else actual,
        (
            expected.to(torch.float32)
            if expected.dtype.is_floating_point
            else expected
        ),
        equal_nan=equal_nan,
        **tol,
    )


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

_EPS = 1e-6


def _case(rows, dim, scale_rows=None, seed=0):
    g = create_generator(cfg.device, seed=seed)

    def _t(*shape):
        if flaggems_sglang.vendor_name == "enflame":
            # enflame device randn rejects CPU generators; draw on CPU and move.
            return (
                torch.randn(
                    *shape, dtype=torch.float32, device="cpu", generator=g
                )
                .to(torch.bfloat16)
                .to(cfg.device)
            )
        return torch.randn(
            *shape, dtype=torch.float32, device=cfg.device, generator=g
        ).to(torch.bfloat16)

    scale_rows = scale_rows or rows
    return dict(
        x=_t(rows, dim).contiguous(),
        weight=_t(dim).contiguous(),
        scale=_t(scale_rows, dim).contiguous(),
        eps=_EPS,
        check=_check,
    )


def _check(actual, expected):
    # Three chained bf16 roundings (norm, weight, scale): a stray element
    # can sit one ulp off the reference's rounding, ~1.6% relative at bf16.
    assert_close(actual, expected, atol=2e-2, rtol=2e-2)


_CASE_FACTORIES = [
    lambda: _case(32, 2048),
    lambda: _case(1024, 4096),
    # broadcast: one scale row per 8 x rows
    lambda: _case(64, 1536, scale_rows=8),
    lambda: _case(7, 256),
] + [
    (lambda r, d: lambda: _case(r, d))(r, d)
    for r in (8, 64, 1024, 8192)
    for d in (2048, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.rmsnorm_scale
def test_rmsnorm_scale(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("rmsnorm_scale")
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
        candidate = get_candidate("rmsnorm_scale", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("diffusion/rmsnorm_scale ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("diffusion/rmsnorm_scale not yet implemented")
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

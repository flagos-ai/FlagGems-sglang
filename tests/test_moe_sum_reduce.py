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

"""Correctness test for moe/moe_sum_reduce."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate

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
# Cases (from kernel-comp-baseline/problems/moe/moe_sum_reduce/cases.py)
# ---------------------------------------------------------------------------


def _case(T, top_k, H, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device=flaggems_sglang.device).manual_seed(seed)
    x = torch.randn(
        T,
        top_k,
        H,
        generator=g,
        device=flaggems_sglang.device,
        dtype=torch.float32,
    ).to(dtype)
    return dict(input=x, routed_scaling_factor=2.5, check=_check)


def _check(actual, expected):
    assert_close(actual, expected)


_CASE_FACTORIES = [
    lambda: _case(7, 2, 128),
    lambda: _case(83, 4, 512),
    lambda: _case(3, 8, 2048),
]
_CASE_FACTORIES += [
    (lambda t=t: _case(t, 8, 7168)) for t in (1, 8, 64, 512, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.moe_sum_reduce
def test_moe_sum_reduce(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("moe_sum_reduce")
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
        candidate = get_candidate("moe_sum_reduce", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/moe_sum_reduce ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/moe_sum_reduce not yet implemented")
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


@pytest.mark.moe_sum_reduce
@pytest.mark.parametrize("rows", [0, 1023, 1024, 1025])
def test_preallocated_expert_sum(rows):
    op = flaggems_sglang.get_op("moe_sum_reduce")
    x = torch.randn(
        (rows, 8, 257), device=flaggems_sglang.device, dtype=torch.bfloat16
    )
    dest = x.new_empty((rows, 257))
    assert op(x, 0.5, output=dest) is dest
    torch.testing.assert_close(
        dest.cpu(), (x.cpu().float().sum(1) * 0.5).bfloat16()
    )
    with pytest.raises(ValueError):
        op(x, 0.5, output=dest[:, :128])

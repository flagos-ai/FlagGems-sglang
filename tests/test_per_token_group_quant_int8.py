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

"""Correctness test for quantization/per_token_group_quant_int8."""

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
# Cases (from kernel-comp-baseline/problems/quantization/per_token_group_quant_int8/cases.py)
# ---------------------------------------------------------------------------


def _x(m, k, dtype=torch.bfloat16, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    # enflame device RNG rejects the CPU generator from create_generator.
    rng_device = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    x = (
        torch.rand(
            m,
            k,
            generator=g,
            device=rng_device,
            dtype=torch.float32,
        )
        * 2
        - 1
    ).to(dtype)
    if flaggems_sglang.vendor_name == "enflame":
        x = x.to(flaggems_sglang.device)
    return x.contiguous()


def _check(actual, expected):
    aq, asc = actual
    eq, esc = expected
    assert_close(asc, esc, dtype=torch.float32)
    a_deq = aq.to(torch.float32) * asc.repeat_interleave(
        aq.shape[-1] // asc.shape[-1], dim=-1
    )
    e_deq = eq.to(torch.float32) * esc.repeat_interleave(
        eq.shape[-1] // esc.shape[-1], dim=-1
    )
    atol, rtol = 2e-2, 2e-2
    mismatch = (a_deq - e_deq).abs() > (atol + rtol * e_deq.abs())
    assert (
        mismatch.float().mean() < 1e-2
    ), "too many int8 rounding-boundary mismatches"


_CASE_FACTORIES = [
    lambda: dict(x=_x(7, 128), group_size=128, check=_check),
    lambda: dict(x=_x(83, 512), group_size=128, check=_check),
    lambda: dict(x=_x(256, 4096), group_size=128, check=_check),
    lambda: dict(x=_x(3, 256), group_size=64, check=_check),
]
_CASE_FACTORIES += [
    (lambda m=m, k=k: dict(x=_x(m, k), group_size=128, check=_check))
    for m in (1, 8, 64, 512, 4096)
    for k in (2048, 4096, 8192)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.per_token_group_quant_int8
def test_per_token_group_quant_int8(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("per_token_group_quant_int8")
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
            "per_token_group_quant_int8", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "quantization/per_token_group_quant_int8 ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "quantization/per_token_group_quant_int8 not yet implemented"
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

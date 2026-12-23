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

"""Correctness test for diffusion/indexed_scale_shift."""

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
# Cases (from
# kernel-comp-baseline/problems/diffusion/indexed_scale_shift/cases.py)
# ---------------------------------------------------------------------------


def _case(rows, hidden, variants=8, seed=0):
    g = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame create_generator returns a CPU generator, which device RNG rejects.
        x = torch.randn(rows, hidden, device="cpu", generator=g).to(
            torch.bfloat16
        )
        shift = torch.randn(variants, hidden, device="cpu", generator=g).to(
            torch.bfloat16
        )
        scale = torch.randn(variants, hidden, device="cpu", generator=g).to(
            torch.bfloat16
        )
        indices = torch.randint(
            0,
            variants,
            (rows,),
            dtype=torch.int32,
            device="cpu",
            generator=g,
        )
        return dict(
            x=x.to(cfg.device),
            shift=shift.to(cfg.device),
            scale=scale.to(cfg.device),
            indices=indices.to(cfg.device),
            check=assert_close,
        )
    return dict(
        x=torch.randn(rows, hidden, device=cfg.device, generator=g).to(
            torch.bfloat16
        ),
        shift=torch.randn(variants, hidden, device=cfg.device, generator=g).to(
            torch.bfloat16
        ),
        scale=torch.randn(variants, hidden, device=cfg.device, generator=g).to(
            torch.bfloat16
        ),
        indices=torch.randint(
            0,
            variants,
            (rows,),
            dtype=torch.int32,
            device=cfg.device,
            generator=g,
        ),
        check=assert_close,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 1024),
    lambda: _case(37, 2048, seed=1),
    lambda: _case(1024, 3072, seed=2),
    lambda: _case(8192, 1536, variants=32, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.indexed_scale_shift
def test_indexed_scale_shift(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("indexed_scale_shift")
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
        candidate = get_candidate("indexed_scale_shift", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("diffusion/indexed_scale_shift ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("diffusion/indexed_scale_shift not yet implemented")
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

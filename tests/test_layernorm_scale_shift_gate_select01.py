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

"""Correctness test for diffusion/layernorm_scale_shift_gate_select01."""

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


def _case(b, length, c, seed=0, dtype=torch.bfloat16, affine=False):
    g = create_generator(cfg.device, seed=seed)
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else cfg.device

    def _t(*shape):
        x = torch.randn(
            *shape, dtype=torch.float32, device=src, generator=g
        ).to(dtype)
        if src != cfg.device:
            x = x.to(cfg.device)
        return x

    def _index():
        idx = torch.randint(
            0,
            2,
            (b, length),
            device=src,
            generator=g,
            dtype=torch.int32,
        )
        if src != cfg.device:
            idx = idx.to(cfg.device)
        return idx

    return dict(
        x=_t(b, length, c).contiguous(),
        weight=_t(c).contiguous() if affine else None,
        bias=_t(c).contiguous() if affine else None,
        scale0=_t(b, c).contiguous(),
        shift0=_t(b, c).contiguous(),
        gate0=_t(b, c).contiguous(),
        scale1=_t(b, c).contiguous(),
        shift1=_t(b, c).contiguous(),
        gate1=_t(b, c).contiguous(),
        index=_index(),
        eps=_EPS,
        check=_check,
    )


def _check(actual, expected):
    for a, e in zip(actual, expected):
        assert_close(a, e)


_CASE_FACTORIES = [
    lambda: _case(1, 64, 1536),
    lambda: _case(2, 1024, 2240),
    lambda: _case(4, 77, 1024, affine=True),
] + [
    (lambda b, s: lambda: _case(b, s, 2240))(b, s)
    for b in (1, 2, 8)
    for s in (77, 1024, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.layernorm_scale_shift_gate_select01
def test_layernorm_scale_shift_gate_select01(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("layernorm_scale_shift_gate_select01")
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
            "layernorm_scale_shift_gate_select01", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "diffusion/layernorm_scale_shift_gate_select01 ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "diffusion/layernorm_scale_shift_gate_select01 not yet implemented"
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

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

"""Correctness test for elementwise/bias_gelu_tanh."""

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


def _case(shape, dtype, seed=0):
    g = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn rejects a CPU generator for a device tensor; build on CPU then move.
        x = (
            torch.randn(*shape, dtype=torch.float32, device="cpu", generator=g)
            .to(dtype)
            .to(cfg.device)
        )
        bias = (
            torch.randn(
                shape[-1], dtype=torch.float32, device="cpu", generator=g
            )
            .to(dtype)
            .to(cfg.device)
        )
        return dict(x=x, bias=bias, check=assert_close)
    x = torch.randn(
        *shape, dtype=torch.float32, device=cfg.device, generator=g
    ).to(dtype)
    bias = torch.randn(
        shape[-1], dtype=torch.float32, device=cfg.device, generator=g
    ).to(dtype)
    return dict(x=x, bias=bias, check=assert_close)


# (shape, dtype) — H % 8 == 0 as the kernel requires.
_BENCH_SPECS = [
    (shape, dtype)
    for dtype in (torch.float16, torch.bfloat16)
    for shape in ((1, 128), (7, 512), (128, 4096), (1024, 4096))
]
_EXTRA_SPECS = [
    ((2, 7, 512), torch.float16),
    ((2, 7, 512), torch.bfloat16),
]

_CASE_FACTORIES = [
    (lambda s, d: lambda: _case(s, d))(s, d) for s, d in _EXTRA_SPECS
] + [(lambda s, d: lambda: _case(s, d))(s, d) for s, d in _BENCH_SPECS]


CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.bias_gelu_tanh
def test_bias_gelu_tanh(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("bias_gelu_tanh")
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
        candidate = get_candidate("bias_gelu_tanh", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("elementwise/bias_gelu_tanh ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("elementwise/bias_gelu_tanh not yet implemented")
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

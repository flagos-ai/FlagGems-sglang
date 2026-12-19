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

"""Correctness test for activation_norm/silu_and_mul."""

from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)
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
# Cases (from kernel-comp-baseline/problems/activation_norm/silu_and_mul/cases.py)
# ---------------------------------------------------------------------------


def _x(bs, d, dtype=torch.bfloat16, seed=0):
    device = cfg.device
    enflame = flaggems_sglang.vendor_name == "enflame"
    # enflame device randn rejects the CPU generator returned by create_generator.
    src = "cpu" if enflame else device
    g = create_generator(src, seed=seed)
    x = torch.randn(
        bs, 2 * d, dtype=torch.float32, device=src, generator=g
    ).to(dtype)
    if enflame:
        x = x.to(device)
    return x


def _check(actual, expected):
    assert_close(actual, expected)


_CASE_FACTORIES = [
    lambda: dict(hidden_states=_x(7, 16), check=_check),
    lambda: dict(hidden_states=_x(83, 1024), check=_check),
    lambda: dict(hidden_states=_x(48, 3072), check=_check),
    lambda: dict(hidden_states=_x(1, 8192), check=_check),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))

# Benchmark cases are not parametrized by this module; keep them as
# zero-arg factories so importing the module allocates nothing.
_BENCH_CASE_FACTORIES = [
    (lambda bs=bs, d=d: dict(hidden_states=_x(bs, d), check=_check))
    for bs in (1, 8, 64, 512, 4096)
    for d in (1024, 4096, 8192)
]


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.silu_and_mul
def test_silu_and_mul(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("silu_and_mul")
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    expected = reference(**kwargs)

    try:
        candidate = get_candidate("silu_and_mul", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("activation_norm/silu_and_mul ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("activation_norm/silu_and_mul not yet implemented")
        return

    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        assert_close(actual, expected)
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if isinstance(e, torch.Tensor):
                assert_close(a, e)
    if check is not None:
        case["check"] = check


@pytest.mark.silu_and_mul
@pytest.mark.skipif(
    flaggems_sglang.vendor_name != "metax"
    or not torch.cuda.is_available()
    or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 narrow prefill specialization",
)
@pytest.mark.parametrize(
    "rows,d,dtype,strided,fast",
    [
        (2049, 256, torch.bfloat16, False, True),
        (4096, 256, torch.bfloat16, False, True),
        (8191, 256, torch.bfloat16, False, True),
        (8192, 256, torch.bfloat16, False, True),
        (2048, 256, torch.bfloat16, False, False),
        (8193, 256, torch.bfloat16, False, False),
        (2051, 256, torch.float16, False, False),
        (2051, 256, torch.bfloat16, True, False),
        (2051, 255, torch.bfloat16, False, False),
        (0, 256, torch.bfloat16, False, False),
    ],
)
def test_silu_and_mul_c588_dispatch(rows, d, dtype, strided, fast):
    x = _x(rows, d * (2 if strided else 1), dtype)
    if strided:
        x = x[:, ::2]
    reference = get_reference("silu_and_mul")
    op = get_candidate("silu_and_mul", reference=reference)
    expected = reference(x)
    if reference_mode_enabled():
        assert_close(op(x), expected)
        return
    assert op.__module__.endswith("._metax.ops.silu_and_mul")
    backend = import_module(op.__module__)
    upstream = backend._generic(x)
    with patch.object(backend, "_generic", wraps=backend._generic) as fallback:
        actual = op(x)
    assert fallback.call_count == int(not fast)
    torch.testing.assert_close(actual, upstream, atol=0, rtol=0)
    assert_close(actual, expected)

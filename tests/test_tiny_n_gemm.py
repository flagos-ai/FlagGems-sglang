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

"""Correctness test for gemm/tiny_n_gemm."""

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
# Cases (from kernel-comp-baseline/problems/gemm/tiny_n_gemm/cases.py)
# ---------------------------------------------------------------------------


def _case(m, n, k, out_dtype=torch.bfloat16, seed=0):
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device RNG rejects the CPU generator returned by create_generator.
        g = torch.Generator(device=cfg.device).manual_seed(seed)
    else:
        g = create_generator(cfg.device, seed=seed)
    x = torch.randn(m, k, device=cfg.device, generator=g).to(torch.bfloat16)
    w = torch.randn(n, k, device=cfg.device, generator=g).to(torch.bfloat16)
    return dict(x=x, w=w, out_dtype=out_dtype, check=assert_close)


_CASE_FACTORIES = [
    lambda: _case(1, 1536, 7168),
    lambda: _case(4, 2048, 4096, seed=1),
    lambda: _case(8, 512, 2048, out_dtype=torch.float32, seed=2),
    lambda: _case(16, 1024, 4096, seed=3),
    lambda: _case(4, 512, 1000, seed=4),
    lambda: _case(2, 64, 2000, out_dtype=torch.float32, seed=5),
    lambda: _case(16, 96, 300, seed=6),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.tiny_n_gemm
def test_tiny_n_gemm(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("tiny_n_gemm")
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
        candidate = get_candidate("tiny_n_gemm", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("gemm/tiny_n_gemm ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("gemm/tiny_n_gemm not yet implemented")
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


@pytest.mark.tiny_n_gemm
@pytest.mark.parametrize("m,k", [(17, 256), (32, 256), (33, 273)])
def test_tiny_n_gemm_hygon_m_tiles(m, k):
    if flaggems_sglang.vendor_name != "hygon":
        pytest.skip("Hygon split-K M-tile regression")
    rows = torch.arange(1, m + 1, dtype=torch.float32, device=cfg.device)
    x = rows[:, None].expand(m, k).to(torch.bfloat16).contiguous()
    w = torch.ones((19, k), device=cfg.device, dtype=torch.bfloat16)
    actual = flaggems_sglang.tiny_n_gemm(x, w, torch.float32)
    torch.testing.assert_close(
        actual, (rows[:, None] * k).expand_as(actual), atol=0, rtol=0
    )

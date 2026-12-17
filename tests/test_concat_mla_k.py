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

"""Correctness test for attention/concat_mla_k."""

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
# Cases (from kernel-comp-baseline/problems/attention/concat_mla_k/cases.py)
# ---------------------------------------------------------------------------


def _rand(*shape, seed=0):
    g = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device randn rejects generator devices; draw on CPU.
        return (
            torch.randn(*shape, dtype=torch.float32, device="cpu", generator=g)
            .to(torch.bfloat16)
            .to(cfg.device)
        )
    return torch.randn(
        *shape, dtype=torch.float32, device=cfg.device, generator=g
    ).to(torch.bfloat16)


def _case(num_tokens, num_heads=128, nope_dim=128, rope_dim=64, seed=0):
    return dict(
        k=_rand(num_tokens, num_heads, nope_dim + rope_dim, seed=seed),
        k_nope=_rand(num_tokens, num_heads, nope_dim, seed=seed + 1),
        k_rope=_rand(num_tokens, 1, rope_dim, seed=seed + 2),
        check=assert_close,
    )


_CASE_FACTORIES = [
    lambda: _case(1),
    lambda: _case(17, seed=3),
    lambda: _case(256, seed=6),
    lambda: _case(1024, seed=9),
]
_CASE_FACTORIES += [(lambda t=t: _case(t)) for t in (1, 8, 64, 512, 4096)]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))

# 关键约定：bench cases 合并进 accuracy cases


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.concat_mla_k
def test_concat_mla_k(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("concat_mla_k")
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
        candidate = get_candidate("concat_mla_k", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("attention/concat_mla_k ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("attention/concat_mla_k not yet implemented")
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

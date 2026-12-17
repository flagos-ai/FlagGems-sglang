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

"""Correctness test for mamba/layernorm_gated."""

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
# Cases (from kernel-comp-baseline/problems/mamba/layernorm_gated/cases.py)
# ---------------------------------------------------------------------------


def _case(
    m,
    n,
    group_size=None,
    has_z=True,
    norm_before_gate=True,
    is_rms_norm=True,
    dtype=torch.bfloat16,
    seed=0,
):
    g = create_generator(flaggems_sglang.device, seed=seed)
    src = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    x = torch.randn(m, n, generator=g, device=src, dtype=torch.float32).to(
        dtype
    )
    weight = torch.randn(n, generator=g, device=src, dtype=torch.float32).to(
        dtype
    )
    bias = torch.randn(n, generator=g, device=src, dtype=torch.float32).to(
        dtype
    )
    z = None
    if has_z:
        z = torch.randn(
            m,
            n,
            generator=g,
            device=src,
            dtype=torch.float32,
        ).to(dtype)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame sampling rejects CPU generators; draw on CPU then move.
        x = x.to(flaggems_sglang.device)
        weight = weight.to(flaggems_sglang.device)
        bias = bias.to(flaggems_sglang.device)
        if z is not None:
            z = z.to(flaggems_sglang.device)
    return dict(
        x=x,
        weight=weight,
        bias=bias,
        eps=1e-5,
        z=z,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 64),
    lambda: _case(37, 256, group_size=64),
    lambda: _case(83, 512, group_size=128, norm_before_gate=False),
    lambda: _case(4, 1024, is_rms_norm=False, has_z=False),
]
_CASE_FACTORIES += [
    (lambda m=m: _case(m, 4096, group_size=128)) for m in (1, 8, 64, 512, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.mamba_layernorm_gated
def test_mamba_layernorm_gated(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("mamba_layernorm_gated")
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
        candidate = get_candidate("mamba_layernorm_gated", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("mamba/layernorm_gated ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("mamba/layernorm_gated not yet implemented")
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

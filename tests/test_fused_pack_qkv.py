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

"""Correctness test for diffusion/fused_pack_qkv."""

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
# kernel-comp-baseline/problems/diffusion/fused_pack_qkv/cases.py)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)


def _case(bs, seq, num_heads=16, head_dim=128, keep=0.6, seed=0):
    g = create_generator(cfg.device, seed=seed)
    # GCU randn rejects a CPU generator on device tensors; draw on CPU.
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else cfg.device

    def r():
        x = torch.randn(
            bs, seq, num_heads, head_dim, device=src, generator=g
        ).to(torch.bfloat16)
        if src != cfg.device:
            x = x.to(cfg.device)
        return x

    total = bs * seq
    n_valid = max(1, int(total * keep))
    # torch_gcu randperm hangs on-device; generate on CPU then move.
    indices = (
        torch.randperm(total, generator=create_generator("cpu", seed=seed))[
            :n_valid
        ]
        .to(torch.int64)
        .to(cfg.device)
    )
    return dict(q=r(), k=r(), v=r(), indices=indices, check=_check)


_CASE_FACTORIES = [
    lambda: _case(1, 8),
    lambda: _case(2, 64, seed=1),
    lambda: _case(1, 1024, num_heads=8, seed=2),
    lambda: _case(4, 256, head_dim=64, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.fused_pack_qkv
def test_fused_pack_qkv(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("fused_pack_qkv")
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
        candidate = get_candidate("fused_pack_qkv", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("diffusion/fused_pack_qkv ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("diffusion/fused_pack_qkv not yet implemented")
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

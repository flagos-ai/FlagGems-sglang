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

"""Correctness test for moe/fused_moe_gemm."""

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
# Cases (from kernel-comp-baseline/problems/moe/fused_moe_gemm/cases.py)
# ---------------------------------------------------------------------------


def _case(T, E, N, K, top_k, dtype=torch.bfloat16, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device RNG rejects a CPU generator; draw on CPU then move.
        A = (
            torch.randn(T, K, generator=g, device="cpu", dtype=torch.float32)
            .to(flaggems_sglang.device)
            .to(dtype)
        )
        B = (
            torch.randn(
                E,
                N,
                K,
                generator=g,
                device="cpu",
                dtype=torch.float32,
            )
            .to(flaggems_sglang.device)
            .to(dtype)
        )
        topk_ids = torch.randint(
            0,
            E,
            (T, top_k),
            dtype=torch.int32,
            device="cpu",
            generator=g,
        ).to(flaggems_sglang.device)
        topk_weights = torch.rand(
            T,
            top_k,
            device="cpu",
            generator=g,
            dtype=torch.float32,
        ).to(flaggems_sglang.device)
    else:
        A = torch.randn(
            T,
            K,
            generator=g,
            device=flaggems_sglang.device,
            dtype=torch.float32,
        ).to(dtype)
        B = torch.randn(
            E,
            N,
            K,
            generator=g,
            device=flaggems_sglang.device,
            dtype=torch.float32,
        ).to(dtype)
        topk_ids = torch.randint(
            0,
            E,
            (T, top_k),
            dtype=torch.int32,
            device=flaggems_sglang.device,
            generator=g,
        )
        topk_weights = torch.rand(
            T,
            top_k,
            device=flaggems_sglang.device,
            generator=g,
            dtype=torch.float32,
        )

    return dict(
        A=A,
        B=B,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        top_k=top_k,
        check=_check,
    )


def _check(actual, expected):
    assert_close(actual, expected, atol=0.5, rtol=1e-2)


_CASE_FACTORIES = [
    lambda: _case(8, 4, 64, 128, 2),
    lambda: _case(17, 8, 128, 256, 2),
    lambda: _case(5, 4, 64, 128, 1),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))

# Benchmark cases are not parametrized by this module; keep them as
# zero-arg factories so importing the module allocates nothing.
_BENCH_CASE_FACTORIES = [
    (lambda t=t: _case(t, 8, 4096, 4096, 2)) for t in (1, 8, 64, 512, 4096)
]


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.fused_moe_gemm
def test_fused_moe_gemm(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("fused_moe_gemm")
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
        candidate = get_candidate("fused_moe_gemm", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/fused_moe_gemm ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/fused_moe_gemm not yet implemented")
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

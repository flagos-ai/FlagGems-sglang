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

"""Correctness test for moe/silu_and_mul_masked."""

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
# Cases (from kernel-comp-baseline/problems/moe/silu_and_mul_masked)
# ---------------------------------------------------------------------------


def _check_factory(masked_m):
    # Rows past ``masked_m[e]`` are not part of the contract, so only the
    # valid prefix of each expert is compared.
    def _check(actual, expected):
        E = masked_m.shape[0]
        for e in range(E):
            n = int(masked_m[e].item())
            if n <= 0:
                continue
            assert_close(actual[e, :n], expected[e, :n])

    return _check


def _case(
    expert_num,
    token_num_padded,
    hidden_dim,
    counts,
    dtype=torch.bfloat16,
    seed=0,
):
    device = flaggems_sglang.device
    enflame = flaggems_sglang.vendor_name == "enflame"
    # enflame device randn rejects the CPU generator from create_generator.
    src = "cpu" if enflame else device
    g = create_generator(device, seed=seed)
    input = torch.randn(
        expert_num,
        token_num_padded,
        hidden_dim,
        generator=g,
        device=src,
        dtype=torch.float32,
    )
    if enflame:
        input = input.to(device)
    input = input.to(dtype)
    masked_m = torch.tensor(counts, dtype=torch.int32, device=device)
    return dict(input=input, masked_m=masked_m, check=_check_factory(masked_m))


_CASE_FACTORIES = [
    lambda: _case(4, 16, 32, [0, 3, 16, 9]),
    lambda: _case(8, 128, 256, [128, 0, 64, 1, 17, 128, 5, 90]),
]
_CASE_FACTORIES += [
    (lambda e=e: _case(e, 256, 4096, [256] * e)) for e in (4, 8, 32)
]
# Half rows of 1024 on the column kernel, whose fused loads only fit a half
# row of 2048, and of 768, which is not a power of two.
_CASE_FACTORIES += [
    lambda: _case(8, 256, 2048, [256, 0, 255, 1, 128, 256, 7, 64]),
    lambda: _case(4, 64, 1536, [64, 0, 17, 63]),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.silu_and_mul_masked
def test_silu_and_mul_masked(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("silu_and_mul_masked")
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
        candidate = get_candidate("silu_and_mul_masked", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/silu_and_mul_masked ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/silu_and_mul_masked not yet implemented")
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


@pytest.mark.silu_and_mul_masked
@pytest.mark.skipif(
    flaggems_sglang.vendor_name != "metax"
    or not torch.cuda.is_available()
    or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 padded-row specialization",
)
@pytest.mark.parametrize(
    "experts,tokens,hidden,counts",
    [
        (4, 256, 4096, [0, 1, 17, 128]),
        (8, 256, 4096, [256, 16, 15, 0] * 2),
        (32, 256, 4096, [255, 16, 1, 0] * 8),
        (8, 256, 4096, [0] * 8),
        (4, 16, 32, [0, 1, 3, 16]),
    ],
)
def test_silu_and_mul_masked_c588_dispatch(experts, tokens, hidden, counts):
    case = _case(experts, tokens, hidden, counts)
    check = case.pop("check")
    reference = get_reference("silu_and_mul_masked")
    op = get_candidate("silu_and_mul_masked", reference=reference)
    if reference_mode_enabled():
        result = op(**case)
    else:
        assert op.__module__.endswith("._metax.ops.silu_and_mul_masked")
        backend = import_module(op.__module__)
        with patch.object(
            backend, "_launch_c588", wraps=backend._launch_c588
        ) as launch:
            result = op(**case)
        assert launch.call_count == int(hidden == 4096)
    assert result.shape == (experts, tokens, hidden // 2)
    check(result, reference(**case))

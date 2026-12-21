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

"""Correctness test for moe/fused_append_shared_experts."""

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


def _case(m, k, s, n_base=256, scale=0.25, seed=0):
    g = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device sampling rejects a CPU generator; draw on CPU then move.
        topk_ids = torch.randint(
            0,
            n_base,
            (m, k),
            device="cpu",
            generator=g,
            dtype=torch.int32,
        ).to(cfg.device)
        topk_weights = torch.rand(
            m, k, dtype=torch.float32, device="cpu", generator=g
        ).to(cfg.device)
    else:
        topk_ids = torch.randint(
            0,
            n_base,
            (m, k),
            device=cfg.device,
            generator=g,
            dtype=torch.int32,
        )
        topk_weights = torch.rand(
            m, k, dtype=torch.float32, device=cfg.device, generator=g
        )
    return dict(
        topk_ids=topk_ids.contiguous(),
        topk_weights=topk_weights.contiguous(),
        num_fused_shared_experts=s,
        scale_factor=scale,
        N=n_base,
        check=_check,
    )


def _check(actual, expected):
    for a, e in zip(actual, expected):
        assert_close(a, e)


_CASE_FACTORIES = [
    lambda: _case(7, 8, 1),
    lambda: _case(1024, 8, 2),
    lambda: _case(333, 4, 4),
] + [
    (lambda m: lambda: _case(m, 8, 1))(m) for m in (1, 8, 64, 512, 4096, 16384)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.fused_append_shared_experts
def test_fused_append_shared_experts(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("fused_append_shared_experts")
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
            "fused_append_shared_experts", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/fused_append_shared_experts ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/fused_append_shared_experts not yet implemented")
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


@pytest.mark.fused_append_shared_experts
@pytest.mark.skipif(
    flaggems_sglang.vendor_name != "metax"
    or not torch.cuda.is_available()
    or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 dynamic routing specialization",
)
@pytest.mark.parametrize(
    "rows,k,s,scale,n_base,uses_dynamic",
    [
        (7, 4, 1, 0.25, 64, True),
        (513, 4, 1, 0.5, 127, True),
        (4096, 4, 1, 1.0, 256, True),
        (4097, 4, 1, 0.25, 256, False),
        (7, 4, 1, -0.0, 64, False),
        (7, 8, 1, 0.25, 64, False),
        (7, 4, 2, 0.25, 64, False),
    ],
)
def test_append_c588_dynamic_dispatch(rows, k, s, scale, n_base, uses_dynamic):
    case = _case(rows, k, s, n_base, scale)
    case.pop("check")
    if uses_dynamic:
        routed_bits = case["topk_weights"][0].view(torch.int32)
        routed_bits.copy_(
            torch.tensor(
                [0, -(2**31), 0x7FC01234, -0x00800000],
                dtype=torch.int32,
                device=routed_bits.device,
            )
        )
    reference = get_reference("fused_append_shared_experts")
    op = get_candidate("fused_append_shared_experts", reference=reference)
    expected_ids, expected_weights = reference(**case)
    if reference_mode_enabled():
        ids, weights = op(**case)
    else:
        assert op.__module__.endswith(
            "._metax.ops.fused_append_shared_experts"
        )
        backend = import_module(op.__module__)
        kernel = backend._append_dynamic_four_one
        with patch.object(kernel, "run", wraps=kernel.run) as launch:
            ids, weights = op(**case)
        assert launch.call_count == int(uses_dynamic)
    torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)
    if uses_dynamic:
        torch.testing.assert_close(
            weights.view(torch.int32),
            expected_weights.view(torch.int32),
            atol=0,
            rtol=0,
        )
    else:
        torch.testing.assert_close(weights, expected_weights, atol=0, rtol=0)

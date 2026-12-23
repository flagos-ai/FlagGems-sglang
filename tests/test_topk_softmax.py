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

"""Correctness test for moe/topk_softmax."""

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
# Cases
# ---------------------------------------------------------------------------


def _check(actual, expected):
    # The kernel tie-break order is not part of the contract, so compare the
    # selected ids as a set and the sorted weights per row.
    act_w, act_ids = actual
    exp_w, exp_ids = expected
    assert_close(
        act_w.sort(dim=-1, descending=True).values,
        exp_w.sort(dim=-1, descending=True).values,
    )
    torch.testing.assert_close(
        act_ids.sort(dim=-1).values,
        exp_ids.sort(dim=-1).values,
    )


def _case(num_tokens, num_experts, k, renormalize=False, seed=0):
    g = create_generator(cfg.device, seed=seed)
    # fp32 logits keep the top-k ordering well defined: in bf16 equal softmax
    # scores are common at 128+ experts and the tie-break order is unspecified.
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device randn rejects a CPU generator; draw on CPU then move.
        gating = torch.randn(
            num_tokens, num_experts, device="cpu", generator=g
        ).to(cfg.device)
    else:
        gating = torch.randn(
            num_tokens, num_experts, device=cfg.device, generator=g
        )
    return dict(
        topk_weights=torch.zeros(
            num_tokens, k, dtype=torch.float32, device=cfg.device
        ),
        topk_ids=torch.zeros(
            num_tokens, k, dtype=torch.int32, device=cfg.device
        ),
        gating_output=gating,
        renormalize=renormalize,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 256, 8),
    lambda: _case(37, 128, 6, renormalize=True, seed=1),
    lambda: _case(512, 64, 4, seed=2),
    lambda: _case(1024, 256, 8, renormalize=True, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.topk_softmax
def test_topk_softmax(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("topk_softmax")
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
        candidate = get_candidate("topk_softmax", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/topk_softmax ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/topk_softmax not yet implemented")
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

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

"""Correctness test for speculative/draft_topk1."""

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
# Cases (from kernel-comp-baseline/problems/speculative/draft_topk1/cases.py)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    a_p, a_idx, a_pos, a_dt = actual
    e_p, e_idx, e_pos, e_dt = expected
    assert_close(a_p, e_p, dtype=torch.float32)
    assert torch.equal(a_idx, e_idx), "argmax index mismatch"
    assert torch.equal(a_pos, e_pos), "positions mismatch"
    if a_dt is not None:
        assert torch.equal(a_dt, e_dt), "draft_tokens mismatch"


def _case(
    bs,
    vocab_size,
    with_draft_tokens=False,
    draft_token_column=0,
    num_draft_cols=4,
    seed=0,
):
    g = create_generator(flaggems_sglang.device, seed=seed)
    rng_device = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    next_token_logits = torch.randn(
        bs,
        vocab_size,
        generator=g,
        device=rng_device,
        dtype=torch.float32,
    )
    positions = torch.randint(
        0,
        4096,
        (bs,),
        generator=g,
        device=rng_device,
        dtype=torch.int64,
    )

    draft_tokens = None
    if with_draft_tokens:
        draft_tokens = torch.randint(
            0,
            vocab_size,
            (bs, num_draft_cols),
            generator=g,
            device=rng_device,
            dtype=torch.int64,
        )
    if flaggems_sglang.vendor_name == "enflame":
        next_token_logits = next_token_logits.to(flaggems_sglang.device)
        positions = positions.to(flaggems_sglang.device)
        if draft_tokens is not None:
            draft_tokens = draft_tokens.to(flaggems_sglang.device)

    return dict(
        next_token_logits=next_token_logits,
        positions=positions,
        draft_tokens=draft_tokens,
        draft_token_column=draft_token_column,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 32000),
    lambda: _case(37, 12000, with_draft_tokens=True, draft_token_column=2),
    lambda: _case(129, 8192 + 500),
    lambda: _case(8, 151936, with_draft_tokens=True, draft_token_column=0),
]
_CASE_FACTORIES += [
    (lambda bs=bs: _case(bs, 151936, with_draft_tokens=True))
    for bs in (1, 8, 64, 512)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.draft_topk1
def test_draft_topk1(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("draft_topk1")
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
        candidate = get_candidate("draft_topk1", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("speculative/draft_topk1 ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("speculative/draft_topk1 not yet implemented")
        return

    # Compare
    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        assert_close(actual, expected)
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if a is None and e is None:
                continue
            if isinstance(e, torch.Tensor):
                assert_close(a, e)
    # Restore check for reuse
    if check is not None:
        case["check"] = check

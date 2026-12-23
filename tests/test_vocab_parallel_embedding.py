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

"""Correctness test for utility/vocab_parallel_embedding."""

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
# kernel-comp-baseline/problems/utility/vocab_parallel_embedding/cases.py)
# ---------------------------------------------------------------------------


def _case(num_tokens, hidden=4096, seed=0):
    enflame = flaggems_sglang.vendor_name == "enflame"
    g = create_generator(cfg.device, seed=seed)
    # enflame create_generator yields a CPU generator, which device RNG rejects.
    draw_device = "cpu" if enflame else cfg.device
    org_start, org_end = 1000, 5000
    padding = 8
    added_start, added_end = 20000, 20064
    local_vocab = (org_end - org_start) + padding + (added_end - added_start)
    weight = torch.randn(
        local_vocab, hidden, device=draw_device, generator=g
    ).to(torch.bfloat16)
    # A mix of in-window, added-window and out-of-window tokens.
    tokens = torch.randint(
        0,
        30000,
        (num_tokens,),
        dtype=torch.int32,
        device=draw_device,
        generator=g,
    )
    tokens[::3] = torch.randint(
        org_start,
        org_end,
        (tokens[::3].numel(),),
        dtype=torch.int32,
        device=draw_device,
        generator=g,
    )
    tokens[1::3] = torch.randint(
        added_start,
        added_end,
        (tokens[1::3].numel(),),
        dtype=torch.int32,
        device=draw_device,
        generator=g,
    )
    if enflame:
        weight = weight.to(cfg.device)
        tokens = tokens.to(cfg.device)
    return dict(
        input_=tokens.contiguous(),
        weight=weight,
        org_vocab_start_index=org_start,
        org_vocab_end_index=org_end,
        num_org_vocab_padding=padding,
        added_vocab_start_index=added_start,
        added_vocab_end_index=added_end,
        check=assert_close,
    )


_CASE_FACTORIES = [
    lambda: _case(1),
    lambda: _case(37, seed=1),
    lambda: _case(512, hidden=2048, seed=2),
    lambda: _case(4096, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.vocab_parallel_embedding
def test_vocab_parallel_embedding(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("vocab_parallel_embedding")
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
            "vocab_parallel_embedding", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("utility/vocab_parallel_embedding ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("utility/vocab_parallel_embedding not yet implemented")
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

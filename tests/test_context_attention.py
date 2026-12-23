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

"""Correctness test for attention/context_attention."""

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
# Cases (from kernel-comp-baseline/problems/attention/context_attention/cases.py)
# ---------------------------------------------------------------------------


def _case(
    seq_lens, num_heads, head_dim, is_causal, dtype=torch.float32, seed=0
):
    g = create_generator(flaggems_sglang.device, seed=seed)
    total = sum(seq_lens)
    if flaggems_sglang.vendor_name == "enflame":
        # torch_gcu rejects a CPU generator paired with a device randn.
        q = torch.randn(
            total,
            num_heads,
            head_dim,
            generator=g,
            device="cpu",
            dtype=dtype,
        ).to(flaggems_sglang.device)
        k = torch.randn(
            total,
            num_heads,
            head_dim,
            generator=g,
            device="cpu",
            dtype=dtype,
        ).to(flaggems_sglang.device)
        v = torch.randn(
            total,
            num_heads,
            head_dim,
            generator=g,
            device="cpu",
            dtype=dtype,
        ).to(flaggems_sglang.device)
    else:
        q = torch.randn(
            total,
            num_heads,
            head_dim,
            generator=g,
            device=flaggems_sglang.device,
            dtype=dtype,
        )
        k = torch.randn(
            total,
            num_heads,
            head_dim,
            generator=g,
            device=flaggems_sglang.device,
            dtype=dtype,
        )
        v = torch.randn(
            total,
            num_heads,
            head_dim,
            generator=g,
            device=flaggems_sglang.device,
            dtype=dtype,
        )

    b_start_loc = torch.zeros(
        len(seq_lens), dtype=torch.int32, device=flaggems_sglang.device
    )
    b_start_loc[1:] = torch.cumsum(
        torch.tensor(
            seq_lens[:-1], dtype=torch.int32, device=flaggems_sglang.device
        ),
        0,
    )
    b_seq_len = torch.tensor(
        seq_lens, dtype=torch.int32, device=flaggems_sglang.device
    )
    max_input_len = max(seq_lens)

    return dict(
        q=q,
        k=k,
        v=v,
        b_start_loc=b_start_loc,
        b_seq_len=b_seq_len,
        max_input_len=max_input_len,
        is_causal=is_causal,
        check=_check,
    )


def _check(actual, expected):
    assert_close(actual.to(torch.float32), expected, atol=1e-2, rtol=1e-2)


_CASE_FACTORIES = [
    lambda: _case([8, 12], 4, 128, True),
    lambda: _case([8, 12], 4, 128, False),
    lambda: _case([5, 30, 7], 4, 96, True),
    lambda: _case([20], 4, 80, True),
    lambda: _case([9], 4, 13, True),
]
_CASE_FACTORIES += [
    (lambda bs=bs, seq_len=seq_len: _case([seq_len] * bs, 32, 128, True))
    for bs in (1, 8, 64)
    for seq_len in (128, 2048)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.context_attention
def test_context_attention(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("context_attention")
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
        candidate = get_candidate("context_attention", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("attention/context_attention ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("attention/context_attention not yet implemented")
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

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

"""Correctness test for lora/chunked_embedding_lora_a."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference._lora_batch_utils import make_batch_info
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
        equal_nan=True,
        **tol,
    )


# ---------------------------------------------------------------------------
# Cases (from kernel-comp-baseline/problems/lora/chunked_embedding_lora_a/cases.py)
# ---------------------------------------------------------------------------


def _case(
    seg_lens,
    num_lora,
    r,
    vocab_size,
    permutation="identity",
    dtype=torch.bfloat16,
    seed=0,
):
    g = create_generator(flaggems_sglang.device, seed=seed)
    s = sum(seg_lens)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame create_generator returns a CPU generator; draw on CPU then move.
        input_ids = torch.randint(
            0,
            vocab_size,
            (s,),
            generator=g,
            device=g.device,
            dtype=torch.int64,
        ).to(flaggems_sglang.device)
        weights = (
            torch.randn(
                num_lora,
                r,
                vocab_size,
                generator=g,
                device=g.device,
                dtype=torch.float32,
            )
            .to(dtype)
            .to(flaggems_sglang.device)
        )
    else:
        input_ids = torch.randint(
            0,
            vocab_size,
            (s,),
            generator=g,
            device=flaggems_sglang.device,
            dtype=torch.int64,
        )
        weights = torch.randn(
            num_lora,
            r,
            vocab_size,
            generator=g,
            device=flaggems_sglang.device,
            dtype=torch.float32,
        ).to(dtype)
    weight_indices = [i % num_lora for i in range(len(seg_lens))]
    batch_info = make_batch_info(
        seg_lens,
        weight_indices,
        lora_ranks=[r] * num_lora,
        permutation=permutation,
    )
    return dict(
        input_ids=input_ids,
        weights=weights,
        batch_info=batch_info,
        vocab_size=vocab_size,
    )


_CASE_FACTORIES = [
    lambda: _case([5], 1, 16, 128),
    lambda: _case([3, 7, 0, 12], 2, 32, 512),
    lambda: _case([9, 4], 2, 16, 256, permutation="shuffled"),
    lambda: _case([512] * 8, 4, 32, 32000),
    lambda: _case([2048] * 4, 2, 64, 128256),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.chunked_embedding_lora_a
def test_chunked_embedding_lora_a(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("chunked_embedding_lora_a")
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
            "chunked_embedding_lora_a", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("lora/chunked_embedding_lora_a ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("lora/chunked_embedding_lora_a not yet implemented")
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

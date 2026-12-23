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

"""Correctness test for lora/step_a_q."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference._lora_batch_utils import make_batch_info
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


def _case(
    seg_lens,
    num_lora,
    h,
    qk_nope,
    v_head_dim,
    rank,
    permutation="none",
    dtype=torch.bfloat16,
    seed=0,
):
    g = create_generator(cfg.device, seed=seed)
    s = sum(seg_lens)
    full_k = qk_nope + v_head_dim

    if flaggems_sglang.vendor_name == "enflame":
        # enflame rejects a CPU generator on device draws; draw on CPU then move.
        q_nope = (
            torch.randn(s, h, qk_nope, generator=g, dtype=torch.float32)
            .to(dtype)
            .to(cfg.device)
        )
        b_buf = (
            torch.randn(
                num_lora, h * full_k, rank, generator=g, dtype=torch.float32
            )
            .to(dtype)
            .to(cfg.device)
        )
    else:
        q_nope = torch.randn(
            s, h, qk_nope, generator=g, device=cfg.device, dtype=torch.float32
        ).to(dtype)
        b_buf = torch.randn(
            num_lora,
            h * full_k,
            rank,
            generator=g,
            device=cfg.device,
            dtype=torch.float32,
        ).to(dtype)
    weight_indices = [i % num_lora for i in range(len(seg_lens))]
    batch_info = make_batch_info(
        seg_lens,
        weight_indices,
        lora_ranks=[rank] * num_lora,
        permutation=permutation,
    )
    return dict(
        q_nope=q_nope,
        B_buf=b_buf,
        batch_info=batch_info,
        full_K_per_head=full_k,
    )


_CASE_FACTORIES = [
    lambda: _case([5], 1, 4, 128, 128, 16),
    lambda: _case([3, 7, 0, 12], 2, 8, 128, 128, 32),
    lambda: _case([9, 4], 2, 16, 64, 128, 16, permutation="shuffled"),
    lambda: _case([64] * 8, 4, 128, 128, 128, 32),
    lambda: _case([256] * 4, 2, 128, 64, 128, 16),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.step_a_q
def test_step_a_q(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("step_a_q")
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
        from flaggems_sglang import step_a_q
    except (ImportError, ModuleNotFoundError):
        pytest.skip("lora/step_a_q ops module not found")
        return

    try:
        actual = step_a_q(**kwargs)
    except NotImplementedError:
        pytest.skip("lora/step_a_q not yet implemented")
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

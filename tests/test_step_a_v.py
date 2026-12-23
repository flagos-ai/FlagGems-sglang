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

"""Correctness test for lora/step_a_v."""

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
    kv_lora_rank,
    rank,
    permutation="none",
    dtype=torch.bfloat16,
    seed=0,
):
    g = create_generator(cfg.device, seed=seed)
    s = sum(seg_lens)

    if flaggems_sglang.vendor_name == "enflame":
        # enflame create_generator returns a CPU generator, so draws run on CPU.
        attn_output = (
            torch.randn(
                s,
                h,
                kv_lora_rank,
                generator=g,
                device="cpu",
                dtype=torch.float32,
            )
            .to(dtype)
            .to(cfg.device)
        )
        a_buf = (
            torch.randn(
                num_lora,
                rank,
                kv_lora_rank,
                generator=g,
                device="cpu",
                dtype=torch.float32,
            )
            .to(dtype)
            .to(cfg.device)
        )
    else:
        attn_output = torch.randn(
            s,
            h,
            kv_lora_rank,
            generator=g,
            device=cfg.device,
            dtype=torch.float32,
        ).to(dtype)
        a_buf = torch.randn(
            num_lora,
            rank,
            kv_lora_rank,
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
    return dict(attn_output=attn_output, A_buf=a_buf, batch_info=batch_info)


_CASE_FACTORIES = [
    lambda: _case([5], 1, 4, 128, 16),
    lambda: _case([3, 7, 0, 12], 2, 8, 512, 32),
    lambda: _case([9, 4], 2, 16, 512, 16, permutation="shuffled"),
    lambda: _case([64] * 8, 4, 128, 512, 32),
    lambda: _case([256] * 4, 2, 128, 512, 16),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.step_a_v
def test_step_a_v(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("step_a_v")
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
        from flaggems_sglang import step_a_v
    except (ImportError, ModuleNotFoundError):
        pytest.skip("lora/step_a_v ops module not found")
        return

    try:
        actual = step_a_v(**kwargs)
    except NotImplementedError:
        pytest.skip("lora/step_a_v not yet implemented")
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

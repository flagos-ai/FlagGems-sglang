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

"""Correctness test for lora/gate_up_lora_b."""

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
# Cases (from kernel-comp-baseline/problems/lora/gate_up_lora_b/cases.py)
# ---------------------------------------------------------------------------


def _case(
    seg_lens,
    num_lora,
    r,
    output_dim,
    permutation="none",
    dtype=torch.bfloat16,
    seed=0,
):
    g = create_generator(flaggems_sglang.device, seed=seed)
    # enflame create_generator yields a CPU generator, which device RNG rejects.
    draw_device = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    s = sum(seg_lens)

    x = torch.randn(
        s,
        2 * r,
        generator=g,
        device=draw_device,
        dtype=torch.float32,
    ).to(dtype)
    gate_up_lora_b = torch.randn(
        num_lora,
        2 * output_dim,
        r,
        generator=g,
        device=draw_device,
        dtype=torch.float32,
    ).to(dtype)
    base_output = torch.randn(
        s,
        2 * output_dim,
        generator=g,
        device=draw_device,
        dtype=torch.float32,
    ).to(dtype)
    if flaggems_sglang.vendor_name == "enflame":
        x = x.to(flaggems_sglang.device)
        gate_up_lora_b = gate_up_lora_b.to(flaggems_sglang.device)
        base_output = base_output.to(flaggems_sglang.device)
    weight_indices = [i % num_lora for i in range(len(seg_lens))]
    scalings = [0.5 + 0.25 * i for i in range(num_lora)]
    batch_info = make_batch_info(
        seg_lens,
        weight_indices,
        lora_ranks=[r] * num_lora,
        scalings=scalings,
        permutation=permutation,
    )
    return dict(
        x=x,
        gate_up_lora_b=gate_up_lora_b,
        batch_info=batch_info,
        output_dim=output_dim,
        base_output=base_output,
    )


_CASE_FACTORIES = [
    lambda: _case([5], 1, 16, 64),
    lambda: _case([3, 7, 0, 12], 2, 16, 128),
    lambda: _case([9, 4], 2, 32, 256, permutation="shuffled"),
    lambda: _case([64] * 8, 4, 32, 4096),
    lambda: _case([256] * 4, 2, 64, 4096),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.gate_up_lora_b
def test_gate_up_lora_b(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("gate_up_lora_b")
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
        candidate = get_candidate("gate_up_lora_b", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("lora/gate_up_lora_b ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("lora/gate_up_lora_b not yet implemented")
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

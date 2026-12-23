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

"""Correctness test for lora/qkv_lora_b."""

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
# Cases (from kernel-comp-baseline/problems/lora/qkv_lora_b/cases.py)
# ---------------------------------------------------------------------------


def _case(
    seg_lens,
    num_lora,
    r,
    dq,
    dkv,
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
    output_dim = dq + 2 * dkv
    max_qkv_out_dim = max(dq, dkv)

    x = torch.randn(
        s,
        3 * r,
        generator=g,
        device=draw_device,
        dtype=torch.float32,
    ).to(dtype)
    qkv_lora_b = torch.randn(
        num_lora,
        output_dim,
        r,
        generator=g,
        device=draw_device,
        dtype=torch.float32,
    ).to(dtype)
    base_output = torch.randn(
        s,
        output_dim,
        generator=g,
        device=draw_device,
        dtype=torch.float32,
    ).to(dtype)
    if flaggems_sglang.vendor_name == "enflame":
        x = x.to(flaggems_sglang.device)
        qkv_lora_b = qkv_lora_b.to(flaggems_sglang.device)
        base_output = base_output.to(flaggems_sglang.device)
    output_offset = torch.tensor(
        [0, dq, dq + dkv, dq + 2 * dkv],
        dtype=torch.int32,
        device=flaggems_sglang.device,
    )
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
        qkv_lora_b=qkv_lora_b,
        batch_info=batch_info,
        output_offset=output_offset,
        max_qkv_out_dim=max_qkv_out_dim,
        base_output=base_output,
    )


_CASE_FACTORIES = [
    lambda: _case([5], 1, 16, 64, 32),
    lambda: _case([3, 7, 0, 12], 2, 16, 128, 64),
    lambda: _case([9, 4], 2, 32, 256, 128, permutation="shuffled"),
    lambda: _case([64] * 8, 4, 32, 4096, 1024),
    lambda: _case([256] * 4, 2, 64, 4096, 1024),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.qkv_lora_b
def test_qkv_lora_b(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("qkv_lora_b")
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
        candidate = get_candidate("qkv_lora_b", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("lora/qkv_lora_b ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("lora/qkv_lora_b not yet implemented")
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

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

"""Correctness test for activation_norm/softcap_inplace_logits."""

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
# Cases (from kernel-comp-baseline/problems/activation_norm/
# softcap_inplace_logits)
# ---------------------------------------------------------------------------


def _logits(m, n, dtype=torch.float32, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device RNG rejects the CPU generator from create_generator.
        return (
            torch.randn(
                m,
                n,
                generator=g,
                device="cpu",
                dtype=torch.float32,
            )
            * 20
        ).to(device=flaggems_sglang.device, dtype=dtype)
    return (
        torch.randn(
            m,
            n,
            generator=g,
            device=flaggems_sglang.device,
            dtype=torch.float32,
        )
        * 20
    ).to(dtype)


def _case(m, n, cap=30.0):
    return dict(full_logits=_logits(m, n), final_logit_softcapping=cap)


_CASE_FACTORIES = [
    lambda: _case(1, 17),
    lambda: _case(37, 1024),
    lambda: _case(4, 32000),
]
_CASE_FACTORIES += [
    (lambda m=m, n=n: _case(m, n))
    for m in (1, 8, 64, 512)
    for n in (4096, 32000, 128256)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.softcap_inplace_logits
def test_softcap_inplace_logits(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("softcap_inplace_logits")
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
            "softcap_inplace_logits", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "activation_norm/softcap_inplace_logits ops module not found"
        )
        return

    # The op caps in place, so it runs on a copy: the module-level case
    # tensor stays at its pre-cap value and the case remains reusable.
    kwargs = dict(kwargs, full_logits=kwargs["full_logits"].clone())

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "activation_norm/softcap_inplace_logits not yet implemented"
        )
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


@pytest.mark.softcap_inplace_logits
@pytest.mark.parametrize(
    "n, block, warps",
    [(17, 64, 2), (64, 64, 2), (128, 128, 4), (255, 128, 4), (256, 256, 8)],
)
def test_softcap_cuda_launch(monkeypatch, n, block, warps):
    from importlib import import_module
    from unittest.mock import MagicMock

    op = import_module("flaggems_sglang.ops.softcap_inplace_logits")
    monkeypatch.setattr(op, "device", MagicMock(vendor_name="nvidia"))
    kernel = MagicMock()
    monkeypatch.setattr(op, "_softcap_rows", kernel)
    x = torch.empty(n)
    assert op.softcap_inplace_logits(x, 30.0) is x
    launch = kernel.__getitem__.return_value.call_args.kwargs
    assert launch["BLOCK"] == block
    assert launch["num_warps"] == warps
    assert launch["EVEN"] == (n % block == 0)

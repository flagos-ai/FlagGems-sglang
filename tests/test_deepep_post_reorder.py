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
"""Correctness test for moe/deepep_post_reorder."""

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
# Cases (from kernel-comp-baseline/problems/moe/deepep_post_reorder/cases.py)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    """The kernel's accumulator type depends on routed_scaling_factor: at 1.0 it
    stays bf16, otherwise Triton promotes it to fp32 at the scale multiply. The
    reference accumulates in fp32 either way, so allow a small fraction of
    elements to fall outside tolerance from the bf16-accumulation path."""
    a = actual.float()
    e = expected.float()
    mismatch = (a - e).abs() > (3e-2 + 3e-2 * e.abs())
    assert mismatch.float().mean() < 1e-2, (
        f"{mismatch.float().mean():.4%} of elements outside bf16-accumulation "
        "tolerance"
    )


def _case(num_tokens, topk=8, hidden=4096, scaling=1.0, seed=0):
    g = create_generator(cfg.device, seed=seed)
    n = num_tokens * topk
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device RNG rejects the CPU generator from create_generator.
        down = (
            torch.randn(n, hidden, device=g.device, generator=g)
            .to(torch.bfloat16)
            .to(cfg.device)
        )
    else:
        down = torch.randn(n, hidden, device=cfg.device, generator=g).to(
            torch.bfloat16
        )
    # torch_gcu randperm hangs on-device; generate on CPU then move.
    dst = (
        torch.randperm(n, generator=create_generator("cpu", seed=seed))
        .reshape(num_tokens, topk)
        .to(torch.int32)
        .to(cfg.device)
    )
    if flaggems_sglang.vendor_name == "enflame":
        topk_weights = torch.rand(
            num_tokens,
            topk,
            dtype=torch.float32,
            device=g.device,
            generator=g,
        ).to(cfg.device)
    else:
        topk_weights = torch.rand(
            num_tokens,
            topk,
            dtype=torch.float32,
            device=cfg.device,
            generator=g,
        )
    return dict(
        down_output=down,
        output=torch.zeros(
            num_tokens, hidden, dtype=torch.bfloat16, device=cfg.device
        ),
        src2dst=dst,
        topk_ids=torch.zeros(
            num_tokens, topk, dtype=torch.int32, device=cfg.device
        ),
        topk_weights=topk_weights,
        topk=topk,
        hidden_size=hidden,
        routed_scaling_factor=scaling,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1),
    lambda: _case(17, topk=4, seed=1),
    lambda: _case(256, hidden=2048, scaling=2.5, seed=2),
    lambda: _case(512, topk=2, hidden=7168, seed=3),
]
_CASE_FACTORIES += [
    (lambda t=t: _case(t, hidden=7168, seed=9)) for t in (1, 8, 64, 512, 2048)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.deepep_post_reorder
def test_deepep_post_reorder(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("deepep_post_reorder")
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
        candidate = get_candidate("deepep_post_reorder", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/deepep_post_reorder ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/deepep_post_reorder not yet implemented")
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

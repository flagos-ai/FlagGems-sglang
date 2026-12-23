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

"""Correctness test for kvcache/store_cache_4d."""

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
# kernel-comp-baseline/problems/kvcache/store_cache_4d/cases.py)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def _case(n, num_pages=4096, page_size=64, head_num=8, head_dim=128, seed=0):
    # randperm is generated on CPU and moved: some vendor backends have
    # no on-device kernel for it.
    if flaggems_sglang.vendor_name == "enflame":
        # enflame gcu RNG requires a generator on the same device.
        g = torch.Generator(device=cfg.device).manual_seed(seed)
        perm_g = torch.Generator(device="cpu").manual_seed(seed)
    else:
        g = create_generator(cfg.device, seed=seed)
        perm_g = create_generator("cpu", seed=seed)
    slots = num_pages * page_size
    k_view = torch.zeros(
        num_pages,
        page_size,
        head_num,
        head_dim,
        dtype=torch.bfloat16,
        device=cfg.device,
    )
    v_view = torch.zeros_like(k_view)
    cache_k = torch.randn(
        n, head_num, head_dim, device=cfg.device, generator=g
    ).to(torch.bfloat16)
    cache_v = torch.randn(
        n, head_num, head_dim, device=cfg.device, generator=g
    ).to(torch.bfloat16)
    loc = torch.randperm(slots, device="cpu", generator=perm_g)[:n].to(
        device=cfg.device, dtype=torch.int64
    )
    return dict(
        k_view=k_view,
        v_view=v_view,
        cache_k=cache_k,
        cache_v=cache_v,
        loc=loc,
        page_size=page_size,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1),
    lambda: _case(37, seed=1),
    lambda: _case(512, seed=2),
    lambda: _case(4096, page_size=1, num_pages=262144, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.store_cache_4d
def test_store_cache_4d(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("store_cache_4d")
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
        candidate = get_candidate("store_cache_4d", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("kvcache/store_cache_4d ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("kvcache/store_cache_4d not yet implemented")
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

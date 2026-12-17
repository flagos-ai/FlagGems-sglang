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

"""Correctness test for dsa/quantize_k_cache_fast_separate."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

# torch_gcu aborts the whole process when casting to these dtypes
# on-device (backend CHECK failure); the enflame reference rounds on CPU.
pytestmark = (
    cfg.cast_skip_mark(torch.float8_e4m3fn)
    if flaggems_sglang.vendor_name != "enflame"
    else []
)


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

_FP8_DTYPE = torch.float8_e4m3fn
_DIM_NOPE = 512
_DIM_ROPE = 64


def _check_factory(dim_nope=512, group_size=128):
    def _check(actual, expected):
        a_nope_u8, a_rope_u8 = actual
        e_nope_u8, e_rope_u8 = expected

        a_r = a_rope_u8.view(torch.bfloat16)
        e_r = e_rope_u8.view(torch.bfloat16)
        assert torch.equal(
            a_r, e_r
        ), "rope passthrough bytes must match exactly"

        # fp8 reads are not implemented on the NPU; move raw bytes to CPU
        # and decode there (the CPU tensors need no device round trip).
        a_bytes = a_nope_u8.cpu()
        e_bytes = e_nope_u8.cpu()
        a_q = a_bytes[..., :dim_nope].view(_FP8_DTYPE).to(torch.float32)
        a_s = a_bytes[..., dim_nope:].view(torch.float32)
        e_q = e_bytes[..., :dim_nope].view(_FP8_DTYPE).to(torch.float32)
        e_s = e_bytes[..., dim_nope:].view(torch.float32)
        assert_close(a_s, e_s, dtype=torch.float32)

        a_deq = a_q * a_s.repeat_interleave(group_size, dim=-1)
        e_deq = e_q * e_s.repeat_interleave(group_size, dim=-1)
        atol, rtol = 2e-2, 2e-2
        mismatch = (a_deq - e_deq).abs() > (atol + rtol * e_deq.abs())
        assert (
            mismatch.float().mean() < 2e-2
        ), "too many fp8 rounding-boundary mismatches"

    return _check


def _case(num_tokens, group_size=128, seed=0):
    g = create_generator(cfg.device, seed=seed)
    # torch_gcu rejects a CPU generator paired with a device randn.
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else cfg.device
    k_nope = (
        2 * torch.randn(num_tokens, _DIM_NOPE, generator=g, device=src)
    ).to(torch.bfloat16)
    k_rope = torch.randn(num_tokens, _DIM_ROPE, generator=g, device=src).to(
        torch.bfloat16
    )
    if src != cfg.device:
        k_nope = k_nope.to(cfg.device)
        k_rope = k_rope.to(cfg.device)
    return dict(
        k_nope=k_nope,
        k_rope=k_rope,
        group_size=group_size,
        check=_check_factory(group_size=group_size),
    )


_CASE_FACTORIES = [
    lambda: _case(1),
    lambda: _case(37),
    lambda: _case(256),
] + [(lambda t: lambda: _case(t))(t) for t in (1, 128, 2048, 8192)]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))

# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.quantize_k_cache_fast_separate
def test_quantize_k_cache_fast_separate(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("quantize_k_cache_fast_separate")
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
            "quantize_k_cache_fast_separate", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("dsa/quantize_k_cache_fast_separate ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("dsa/quantize_k_cache_fast_separate not yet implemented")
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

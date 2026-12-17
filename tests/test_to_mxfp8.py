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

"""Correctness test for quantization/to_mxfp8."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.testing.device_utils import widen_fp8
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

# torch_gcu aborts the whole process when casting to these dtypes
# on-device (backend CHECK failure); enflame fp8 casts do not abort.
pytestmark = (
    []
    if flaggems_sglang.vendor_name == "enflame"
    else cfg.cast_skip_mark(torch.float8_e4m3fn)
)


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


def _check(actual, expected):
    aq, asc = actual
    eq, esc = expected
    torch.testing.assert_close(asc, esc)
    rep = aq.shape[-1] // asc.shape[-1]
    # NOTE: torch_npu's aclnnInplaceCopy does not implement fp8e4m3fn, so the
    # fp8 -> fp32 widening must happen on CPU.
    a_deq = widen_fp8(aq) * torch.exp2(asc.float() - 127.0).repeat_interleave(
        rep, dim=-1
    )
    e_deq = widen_fp8(eq) * torch.exp2(esc.float() - 127.0).repeat_interleave(
        rep, dim=-1
    )
    mismatch = (a_deq - e_deq).abs() > (2e-2 + 2e-2 * e_deq.abs())
    assert mismatch.float().mean() < 1e-2, "too many mxfp8 rounding mismatches"


def _case(m, k, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    # torch_gcu rejects a CPU generator paired with a device randn.
    src = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    x = torch.randn(m, k, device=src, generator=g).to(torch.bfloat16)
    if src != flaggems_sglang.device:
        x = x.to(flaggems_sglang.device)
    return dict(x=x, check=_check)


_CORRECTNESS_CASES = [
    lambda: _case(1, 128),
    lambda: _case(37, 512, seed=1),
    lambda: _case(512, 4096, seed=2),
    lambda: _case(1024, 2048, seed=3),
]
_CORRECTNESS_CASES += [
    (lambda m=m, k=k: _case(m, k, seed=9))
    for m in (1, 8, 64, 512, 4096)
    for k in (1024, 4096, 8192)
]


@pytest.mark.parametrize("case_idx", range(len(_CORRECTNESS_CASES)))
@pytest.mark.to_mxfp8
def test_to_mxfp8(case_idx):
    case = _CORRECTNESS_CASES[case_idx]()
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    expected = get_reference("to_mxfp8")(**kwargs)

    if flaggems_sglang.vendor_name == "enflame":
        to_mxfp8 = flaggems_sglang.get_op("to_mxfp8")
        if to_mxfp8 is None:
            pytest.skip("quantization/to_mxfp8 ops module not found")
            return
    else:
        try:
            from flaggems_sglang.ops.to_mxfp8 import to_mxfp8
        except (ImportError, ModuleNotFoundError):
            pytest.skip("quantization/to_mxfp8 ops module not found")
            return

    try:
        actual = to_mxfp8(**kwargs)
    except NotImplementedError:
        pytest.skip("quantization/to_mxfp8 not yet implemented")
        return

    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        assert_close(actual, expected)
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if isinstance(e, torch.Tensor):
                assert_close(a, e)
    if check is not None:
        case["check"] = check

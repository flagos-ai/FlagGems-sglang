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

"""Correctness test for quantization/per_token_group_quant_8bit_v2."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.testing.device_utils import widen_fp8
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

pytestmark = (
    cfg.cast_skip_mark()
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
    torch.testing.assert_close(asc.float(), esc.float(), rtol=2e-2, atol=2e-2)
    rep = aq.shape[-1] // asc.shape[-1]
    # aclnnInplaceCopy has no fp8e4m3fn kernel on Ascend; dequantize via CPU
    # to keep the comparison byte-identical.
    a_deq = widen_fp8(aq) * asc.float().repeat_interleave(rep, dim=-1)
    e_deq = widen_fp8(eq) * esc.float().repeat_interleave(rep, dim=-1)
    mismatch = (a_deq - e_deq).abs() > (2e-2 + 2e-2 * e_deq.abs())
    assert (
        mismatch.float().mean() < 1e-2
    ), "too many fp8 rounding-boundary mismatches"


def _case(m, k, group_size=128, seed=0):
    if flaggems_sglang.vendor_name == "enflame":
        g = torch.Generator(device=flaggems_sglang.device).manual_seed(seed)
    else:
        g = create_generator(flaggems_sglang.device, seed=seed)
    x = (
        torch.randn(m, k, device=flaggems_sglang.device, generator=g)
        .to(torch.bfloat16)
        .contiguous()
    )
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    # aclnnInplaceZero has no fp8e4m3fn kernel on Ascend; allocate int8 and
    # view as fp8 (bytes are identical to a zeroed fp8 buffer).
    return dict(
        input=x,
        output_q=torch.zeros(
            m, k, dtype=torch.int8, device=flaggems_sglang.device
        ).view(torch.float8_e4m3fn),
        output_s=torch.zeros(
            m,
            k // group_size,
            dtype=torch.float32,
            device=flaggems_sglang.device,
        ),
        group_size=group_size,
        eps=1e-10,
        min_8bit=-fp8_max,
        max_8bit=fp8_max,
        check=_check,
    )


_CORRECTNESS_CASES = [
    lambda: _case(1, 512),
    lambda: _case(37, 2048, seed=1),
    lambda: _case(512, 4096, seed=2),
    lambda: _case(2048, 7168, seed=3),
]
_CORRECTNESS_CASES += [
    (lambda m=m, k=k: _case(m, k, seed=9))
    for m in (1, 8, 64, 512, 4096)
    for k in (2048, 4096, 7168)
]


@pytest.mark.parametrize("case_idx", range(len(_CORRECTNESS_CASES)))
@pytest.mark.per_token_group_quant_8bit_v2
def test_per_token_group_quant_8bit_v2(case_idx):
    case = _CORRECTNESS_CASES[case_idx]()
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    expected = get_reference("per_token_group_quant_8bit_v2")(**kwargs)

    if flaggems_sglang.vendor_name == "enflame":
        per_token_group_quant_8bit_v2 = flaggems_sglang.get_op(
            "per_token_group_quant_8bit_v2"
        )
        if per_token_group_quant_8bit_v2 is None:
            pytest.skip(
                "quantization/per_token_group_quant_8bit_v2 ops module not found"
            )
            return
        candidate = per_token_group_quant_8bit_v2
    else:
        # Operator under test
        try:
            candidate = get_candidate("per_token_group_quant_8bit_v2")
        except (ImportError, ModuleNotFoundError):
            pytest.skip(
                "quantization/per_token_group_quant_8bit_v2 ops module not found"
            )
            return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "quantization/per_token_group_quant_8bit_v2 not yet implemented"
        )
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

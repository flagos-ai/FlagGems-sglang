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

"""Correctness test for quantization/per_token_group_quant_fp8."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.testing.device_utils import widen_fp8
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

# torch_gcu aborts the whole process when casting to these dtypes
# on-device (backend CHECK failure); skip every test in this module.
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


def _x(m, k, dtype=torch.bfloat16, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # GCU rejects a CPU generator for device RNG; draw on CPU then move.
        return (
            (
                torch.rand(
                    m, k, generator=g, device="cpu", dtype=torch.float32
                )
                * 2
                - 1
            )
            .to(dtype)
            .to(flaggems_sglang.device)
            .contiguous()
        )
    return (
        (
            torch.rand(
                m,
                k,
                generator=g,
                device=flaggems_sglang.device,
                dtype=torch.float32,
            )
            * 2
            - 1
        )
        .to(dtype)
        .contiguous()
    )


def _check(actual, expected):
    aq, asc = actual
    eq, esc = expected
    if flaggems_sglang.vendor_name == "enflame":
        # Device-side fp8 casts abort on enflame; compare widened values on CPU.
        aq, asc = aq.cpu(), asc.cpu()
        eq, esc = eq.cpu(), esc.cpu()
    assert_close(asc, esc, dtype=torch.float32)
    # NOTE: torch_npu's aclnnInplaceCopy does not implement fp8e4m3fn, so the
    # fp8 -> fp32 widening must happen on CPU.
    a_deq = widen_fp8(aq) * asc.repeat_interleave(
        aq.shape[-1] // asc.shape[-1], dim=-1
    )
    e_deq = widen_fp8(eq) * esc.repeat_interleave(
        eq.shape[-1] // esc.shape[-1], dim=-1
    )
    atol, rtol = 2e-2, 2e-2
    mismatch = (a_deq - e_deq).abs() > (atol + rtol * e_deq.abs())
    assert (
        mismatch.float().mean() < 1e-2
    ), "too many fp8 rounding-boundary mismatches"


_CORRECTNESS_CASES = [
    lambda: dict(x=_x(7, 128), group_size=128, check=_check),
    lambda: dict(x=_x(83, 512), group_size=128, check=_check),
    lambda: dict(x=_x(256, 4096), group_size=128, check=_check),
    lambda: dict(x=_x(3, 256), group_size=64, check=_check),
]
_CORRECTNESS_CASES += [
    (lambda m=m, k=k: dict(x=_x(m, k), group_size=128, check=_check))
    for m in (1, 8, 64, 512, 4096)
    for k in (2048, 4096, 8192)
]


@pytest.mark.parametrize("case_idx", range(len(_CORRECTNESS_CASES)))
@pytest.mark.per_token_group_quant_fp8
def test_per_token_group_quant_fp8(case_idx):
    case = _CORRECTNESS_CASES[case_idx]()
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    reference = get_reference("per_token_group_quant_fp8")
    if flaggems_sglang.vendor_name == "enflame":
        cpu_kwargs = {
            key: value.cpu() if isinstance(value, torch.Tensor) else value
            for key, value in kwargs.items()
        }
        expected = tuple(
            value.to(kwargs["x"].device) for value in reference(**cpu_kwargs)
        )
    else:
        expected = reference(**kwargs)

    # The vendor backend shadows the generic module; importing
    # flaggems_sglang.ops.* directly would bypass that dispatch.
    if flaggems_sglang.vendor_name == "enflame":
        from flaggems_sglang import per_token_group_quant_fp8
    else:
        per_token_group_quant_fp8 = flaggems_sglang.get_op(
            "per_token_group_quant_fp8"
        )
    if per_token_group_quant_fp8 is None:
        pytest.skip(
            "quantization/per_token_group_quant_fp8 ops module not found"
        )
        return

    try:
        actual = per_token_group_quant_fp8(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "quantization/per_token_group_quant_fp8 not yet implemented"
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

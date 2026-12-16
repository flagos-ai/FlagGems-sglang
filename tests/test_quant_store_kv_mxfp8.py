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

"""Correctness test for quantization/quant_store_kv_mxfp8."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.testing.device_utils import widen_fp8
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

# torch_gcu aborts the whole process when casting to these dtypes
# on-device (backend CHECK failure); the enflame reference rounds on CPU.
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


_PAGE = 128


def _case(t, nkv, d, num_pages, seed=0, dtype=torch.bfloat16):
    g = create_generator(flaggems_sglang.device, seed=seed)
    # torch_gcu rejects a CPU generator paired with a device randn.
    src = (
        "cpu"
        if flaggems_sglang.vendor_name == "enflame"
        else flaggems_sglang.device
    )
    k = torch.randn(
        t,
        nkv,
        d,
        dtype=torch.float32,
        device=src,
        generator=g,
    ).to(dtype)
    v = torch.randn(
        t,
        nkv,
        d,
        dtype=torch.float32,
        device=src,
        generator=g,
    ).to(dtype)
    if src != flaggems_sglang.device:
        k = k.to(flaggems_sglang.device)
        v = v.to(flaggems_sglang.device)
    if flaggems_sglang.vendor_name == "enflame":
        cpu_g = torch.Generator(device="cpu").manual_seed(seed)
        slots = torch.randperm(num_pages * _PAGE, generator=cpu_g)[:t].to(
            flaggems_sglang.device
        )
    else:
        slots = torch.randperm(
            num_pages * _PAGE, generator=g, device=flaggems_sglang.device
        )[:t]
    loc = slots.to(torch.int32)

    sf = d // 32
    # aclnnInplaceZero has no fp8 kernel on Ascend; allocate the cache as
    # int8 storage and view the bytes as fp8.
    k_cache = torch.zeros(
        (num_pages * _PAGE, nkv, d),
        dtype=torch.int8,
        device=flaggems_sglang.device,
    ).view(torch.float8_e4m3fn)
    v_cache = torch.zeros_like(k_cache.view(torch.uint8)).view(
        torch.float8_e4m3fn
    )
    sfk = torch.zeros(
        (num_pages, nkv, 32, _PAGE // 32, sf),
        dtype=torch.uint8,
        device=flaggems_sglang.device,
    )
    sfv = torch.zeros_like(sfk)
    return dict(
        k=k.contiguous(),
        v=v.contiguous(),
        loc=loc,
        k_cache=k_cache,
        v_cache=v_cache,
        sfk=sfk,
        sfv=sfv,
        page_size=_PAGE,
        check=_check,
    )


def _check(actual, expected):
    a_kc, a_vc, a_sk, a_sv = actual
    e_kc, e_vc, e_sk, e_sv = expected
    assert_close(a_sk, e_sk)
    assert_close(a_sv, e_sv)
    # aclnnInplaceCopy has no fp8 kernel on Ascend; widen via CPU.
    assert_close(widen_fp8(a_kc), widen_fp8(e_kc), atol=0, rtol=0)
    assert_close(widen_fp8(a_vc), widen_fp8(e_vc), atol=0, rtol=0)


_CORRECTNESS_CASES = [
    lambda: _case(16, 1, 128, num_pages=2),
    lambda: _case(129, 2, 64, num_pages=4),
    lambda: _case(512, 1, 512, num_pages=8),
]
_CORRECTNESS_CASES += [
    (lambda t=t, nkv=nkv: _case(t, nkv, 128, num_pages=max(2, t // _PAGE + 1)))
    for t in (16, 128, 1024, 4096)
    for nkv in (1, 2)
]


@pytest.mark.parametrize("case_idx", range(len(_CORRECTNESS_CASES)))
@pytest.mark.quant_store_kv_mxfp8
def test_quant_store_kv_mxfp8(case_idx):
    case = _CORRECTNESS_CASES[case_idx]()
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    reference_fn = get_reference("quant_store_kv_mxfp8")
    if flaggems_sglang.vendor_name == "enflame":
        cpu_kwargs = {
            key: value.cpu() if isinstance(value, torch.Tensor) else value
            for key, value in kwargs.items()
        }
        expected = tuple(
            value.to(kwargs["k_cache"].device)
            for value in reference_fn(**cpu_kwargs)
        )
    else:
        expected = reference_fn(**kwargs)

    # The vendor backend shadows the generic module; importing
    # flaggems_sglang.ops.* directly would bypass that dispatch.
    if flaggems_sglang.vendor_name == "enflame":
        quant_store_kv_mxfp8 = flaggems_sglang.get_op("quant_store_kv_mxfp8")
        if quant_store_kv_mxfp8 is None:
            pytest.skip(
                "quantization/quant_store_kv_mxfp8 ops module not found"
            )
            return
    else:
        quant_store_kv_mxfp8 = flaggems_sglang.get_op("quant_store_kv_mxfp8")
        if quant_store_kv_mxfp8 is None:
            pytest.skip(
                "quantization/quant_store_kv_mxfp8 ops module not found"
            )
            return

    try:
        actual = quant_store_kv_mxfp8(**kwargs)
    except NotImplementedError:
        pytest.skip("quantization/quant_store_kv_mxfp8 not yet implemented")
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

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

"""Correctness of in-place add + RMSNorm on the input device."""

import os
from functools import partial

import pytest
import torch

import flaggems_sglang
from baseline.triton_add_rmsnorm_ import CASES, EPS
from flaggems_sglang.ops.triton_add_rmsnorm_ import (
    triton_add_rmsnorm_ as triton_baseline,
)
from flaggems_sglang.reference import get_reference, get_tolerance
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)

reference = get_reference("triton_add_rmsnorm_")
VERSIONS = ("v0", "v1", "v2")
pytestmark = pytest.mark.triton_add_rmsnorm_


def _inputs(params, device):
    row_count, hidden_size = params["row_count"], params["hidden_size"]
    input_dtype, weight_dtype = getattr(torch, params["dtype"]), getattr(
        torch, params["weight_dtype"]
    )
    # Independent backing storage also supports zero-row inputs.
    shape = (max(row_count, 1), hidden_size)
    torch.manual_seed(73)
    input_tensor = (
        torch.randn(shape, device=device, dtype=input_dtype) * 0.3
    )[:row_count]
    residual = (torch.randn(shape, device=device, dtype=input_dtype) * 0.1)[
        :row_count
    ]
    weight = (
        torch.randn((hidden_size,), device=device, dtype=weight_dtype) * 0.3
    )
    return input_tensor, residual, weight, EPS


def _check(inputs, versions=VERSIONS, *, include_baseline=True):
    input_tensor, residual, weight, eps = inputs
    assert input_tensor.device.type not in ("cpu", "meta")
    original_weight = weight.clone()
    tolerance = get_tolerance("triton_add_rmsnorm_")[input_tensor.dtype]

    # Keep separate tensors for the in-place calls, including valid empty views.
    expected = reference(input_tensor.clone(), residual.clone(), weight, eps)
    candidates = [triton_baseline] if include_baseline else []
    candidates.extend(partial(call_version, version) for version in versions)
    for candidate in candidates:
        actual_input, actual_residual = (
            (input_tensor.clone(), residual.clone())
            if input_tensor.numel()
            else (input_tensor, residual)
        )
        actual = candidate(actual_input, actual_residual, weight, eps)
        assert actual[0] is actual_input and actual[1] is actual_residual
        torch.testing.assert_close(actual_input, expected[0], **tolerance)
        torch.testing.assert_close(
            actual_residual, expected[1], rtol=0, atol=0
        )
    torch.testing.assert_close(weight, original_weight, rtol=0, atol=0)


def call_version(version, *args):
    previous_version = os.environ.get("GET_FLAGGEMS_VERSION")
    try:
        if version is not None:
            os.environ["GET_FLAGGEMS_VERSION"] = version
        return get_candidate("triton_add_rmsnorm_", reference=reference)(*args)
    finally:
        if previous_version is None:
            os.environ.pop("GET_FLAGGEMS_VERSION", None)
        else:
            os.environ["GET_FLAGGEMS_VERSION"] = previous_version


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_triton_add_rmsnorm(case):
    _, row_count, hidden_size, dtype, weight_dtype = case
    params = dict(
        row_count=row_count,
        hidden_size=hidden_size,
        dtype=dtype,
        weight_dtype=weight_dtype,
    )
    _check(_inputs(params, torch.device(flaggems_sglang.device)))


def test_version_errors(monkeypatch):
    candidate = get_candidate("triton_add_rmsnorm_", reference=reference)
    if reference_mode_enabled() or candidate is triton_baseline:
        pytest.skip("Version validation is specific to optimized backends")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "typo")
    args = _inputs(
        dict(
            row_count=1,
            hidden_size=512,
            dtype="bfloat16",
            weight_dtype="bfloat16",
        ),
        torch.device(flaggems_sglang.device),
    )
    with pytest.raises(ValueError):
        candidate(*args)


def test_default_version(monkeypatch):
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    params = {
        "row_count": 7,
        "hidden_size": 513,
        "dtype": "bfloat16",
        "weight_dtype": "float32",
    }
    _check(
        _inputs(params, torch.device(flaggems_sglang.device)),
        versions=(None,),
    )


@pytest.mark.parametrize(
    "kind", ["alias", "noncontiguous", "too_wide", "weight_shape"]
)
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_invalid_contract(kind, version, monkeypatch):
    candidate = get_candidate("triton_add_rmsnorm_", reference=reference)
    if reference_mode_enabled():
        pytest.skip(
            "Input validation is specific to the Triton implementation"
        )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = torch.device(flaggems_sglang.device)
    params = {
        "row_count": 3,
        "hidden_size": 8193 if kind == "too_wide" else 128,
        "dtype": "float16",
        "weight_dtype": "float32",
    }
    input_tensor, residual, weight, eps = _inputs(params, device)
    if kind == "alias":
        residual = input_tensor
    elif kind == "noncontiguous":
        input_tensor, residual = input_tensor.t(), residual.t()
    elif kind == "weight_shape":
        weight = weight[:-1]
    with pytest.raises(ValueError):
        candidate(input_tensor, residual, weight, eps)


@pytest.mark.parametrize("input_dtype", ["float16", "bfloat16"])
def test_fp32_residual_sum(input_dtype, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    params = {
        "row_count": 5,
        "hidden_size": 513,
        "dtype": input_dtype,
        "weight_dtype": "float32",
    }
    input_tensor, residual, weight, eps = _inputs(
        params, torch.device(flaggems_sglang.device)
    )
    input_tensor.fill_(1)
    # The small addend affects normalization even if the residual store rounds.
    residual.fill_(0.002 if input_dtype == "bfloat16" else 0.0003)
    residual[:, ::2] *= -1
    _check((input_tensor, residual, weight, eps))


@pytest.mark.parametrize(
    "row_count,hidden_size,dtype,weight_dtype",
    [
        (129, 1537, "bfloat16", "bfloat16"),
        (1025, 1023, "bfloat16", "bfloat16"),
        (257, 5121, "bfloat16", "bfloat16"),
    ],
)
def test_v1_partial_tiles(row_count, hidden_size, dtype, weight_dtype):
    params = {
        "row_count": row_count,
        "hidden_size": hidden_size,
        "dtype": dtype,
        "weight_dtype": weight_dtype,
    }
    _check(
        _inputs(params, torch.device(flaggems_sglang.device)),
        versions=("v1", "v2"),
        include_baseline=False,
    )


BOUNDARIES = [
    # (row_count, hidden_size, dtype, weight_dtype, versions)
    (31, 8192, "bfloat16", "bfloat16", VERSIONS),
    (33, 8191, "bfloat16", "bfloat16", VERSIONS),
    (33, 512, "bfloat16", "bfloat16", VERSIONS),
    (127, 1024, "bfloat16", "bfloat16", VERSIONS),
    (128, 5120, "bfloat16", "bfloat16", VERSIONS),
    (129, 1536, "bfloat16", "bfloat16", VERSIONS),
    (255, 1024, "bfloat16", "bfloat16", VERSIONS),
    (256, 1023, "bfloat16", "bfloat16", VERSIONS),
    (257, 2048, "bfloat16", "bfloat16", VERSIONS),
    (511, 5120, "bfloat16", "bfloat16", VERSIONS),
    (513, 5121, "bfloat16", "bfloat16", VERSIONS),
    (639, 6143, "bfloat16", "bfloat16", VERSIONS),
    (640, 7169, "bfloat16", "bfloat16", VERSIONS),
    (1023, 8191, "bfloat16", "bfloat16", VERSIONS),
    (1025, 6145, "bfloat16", "bfloat16", VERSIONS),
    (2047, 8192, "bfloat16", "bfloat16", VERSIONS),
    (2048, 2047, "bfloat16", "bfloat16", VERSIONS),
    (4096, 4608, "bfloat16", "bfloat16", ("v2",)),
    (257, 1025, "float16", "float16", ("v1", "v2")),
    (512, 5119, "float16", "float16", ("v2",)),
    (641, 8191, "bfloat16", "float32", ("v1", "v2")),
    (2048, 4097, "float16", "float32", ("v1", "v2")),
]


@pytest.mark.parametrize(
    "row_count,hidden_size,dtype,weight_dtype,versions", BOUNDARIES
)
def test_dispatch_boundaries(
    row_count, hidden_size, dtype, weight_dtype, versions
):
    params = {
        "row_count": row_count,
        "hidden_size": hidden_size,
        "dtype": dtype,
        "weight_dtype": weight_dtype,
    }
    _check(
        _inputs(params, torch.device(flaggems_sglang.device)),
        versions=versions,
        include_baseline=False,
    )


def test_unaligned_contiguous_buffers():
    device = torch.device(flaggems_sglang.device)
    params = {
        "row_count": 512,
        "hidden_size": 1024,
        "dtype": "bfloat16",
        "weight_dtype": "bfloat16",
    }
    input_tensor, residual, weight, eps = _inputs(params, device)
    expected_input, expected_residual = input_tensor.clone(), residual.clone()
    reference(expected_input, expected_residual, weight, eps)
    for version in ("v0", "v1", "v2"):
        values = []
        for value in (input_tensor, residual, weight):
            backing = torch.empty(
                value.numel() + 1, dtype=value.dtype, device=device
            )
            offset = backing[1:].view_as(value)
            offset.copy_(value)
            assert offset.is_contiguous() and offset.data_ptr() % 16
            values.append(offset)
        result = call_version(version, *values, eps)
        assert result[0] is values[0] and result[1] is values[1]
        torch.testing.assert_close(
            result[0], expected_input, rtol=0.015, atol=0.015
        )
        torch.testing.assert_close(
            result[1], expected_residual, rtol=0, atol=0
        )
        torch.testing.assert_close(values[2], weight, rtol=0, atol=0)


@pytest.mark.parametrize(
    "row_count,hidden_size,dtype",
    [(1024, 6145, "bfloat16"), (1536, 8192, "float16")],
)
def test_wide_fp32_weight_tiles(row_count, hidden_size, dtype):
    params = {
        "row_count": row_count,
        "hidden_size": hidden_size,
        "dtype": dtype,
        "weight_dtype": "float32",
    }
    _check(
        _inputs(params, torch.device(flaggems_sglang.device)),
        versions=("v1", "v2"),
        include_baseline=False,
    )


@pytest.mark.parametrize("row_count,hidden_size", [(7, 5121), (127, 4097)])
def test_small_split_boundaries(row_count, hidden_size):
    params = {
        "row_count": row_count,
        "hidden_size": hidden_size,
        "dtype": "float16",
        "weight_dtype": "float32",
    }
    _check(
        _inputs(params, torch.device(flaggems_sglang.device)),
        versions=("v1", "v2"),
        include_baseline=False,
    )


@pytest.mark.parametrize("version", (None,) + VERSIONS)
def test_fresh_zero_row_tensors(version):
    """Freshly allocated empty inputs share the null storage pointer; they
    are an empty batch, not aliased buffers, and must be returned unchanged."""
    device = torch.device(flaggems_sglang.device)
    for dtype, weight_dtype in (
        ("float16", "float32"),
        ("bfloat16", "bfloat16"),
    ):
        input_tensor = torch.empty(
            (0, 1024), device=device, dtype=getattr(torch, dtype)
        )
        residual = torch.empty(
            (0, 1024), device=device, dtype=getattr(torch, dtype)
        )
        weight = torch.ones(
            (1024,), device=device, dtype=getattr(torch, weight_dtype)
        )
        for op in (triton_baseline, lambda *a: call_version(version, *a)):
            out_x, out_residual = op(input_tensor, residual, weight, EPS)
            assert out_x is input_tensor and out_residual is residual
            assert input_tensor.shape == residual.shape == (0, 1024)
            assert weight.shape == (1024,)

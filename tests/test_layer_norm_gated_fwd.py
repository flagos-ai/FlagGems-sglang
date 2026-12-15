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

"""Correctness test for layer_norm_gated_fwd."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate

from . import conftest

pytestmark = pytest.mark.layer_norm_gated_fwd
_requires_gpu = pytest.mark.skipif(
    flaggems_sglang.device == "cpu"
    or not getattr(torch, flaggems_sglang.device).is_available()
    or not hasattr(flaggems_sglang, "layer_norm_gated_fwd"),
    reason="requires a registered layer_norm_gated_fwd operator and a GPU",
)

DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# T, D, activation, is_rms_norm, has_weight, has_bias, residual_mode.
# Include the dedicated decode path, both sides of the D=512 dispatch
# boundary, and small/decode and large/prefill workloads at common widths.
SHAPES = [
    (t, d, "sigmoid", True, True, False, "none")
    for t, d in (
        (1, 128),
        (32, 128),
        (3072, 128),
        (4096, 128),
        (1, 512),
        (128, 512),
        (1, 513),
        (128, 513),
        (1, 2048),
        (512, 2048),
        (4096, 2048),
        (1, 4096),
        (512, 4096),
    )
]
ORIGINAL_MORE_SHAPES = [
    (37, 128, "swish", False, True, True, "none"),
    (83, 512, "silu", False, True, True, "input"),
    (37, 513, "swish", False, True, True, "fp32"),
    (512, 2048, "swish", True, True, False, "input"),
    (83, 256, "sigmoid", True, False, True, "fp32"),
    (37, 1024, "silu", False, False, False, "none"),
    (3072, 128, "sigmoid", True, True, False, "save_fp32"),
]
# The original suite remains available for like-for-like comparisons.
ORIGINAL_SHAPES = SHAPES + ORIGINAL_MORE_SHAPES
# Exercise expanded RMS specialization, including row-dispatch boundaries.
FOCUSED_RMS_SHAPES = [
    (t, d, "sigmoid", True, True, False, "none")
    for t in (128, 129, 256, 512, 1024, 3071, 3072, 3073, 4096)
    for d in (64, 128, 256, 512)
]
MORE_SHAPES = list(dict.fromkeys(ORIGINAL_MORE_SHAPES + FOCUSED_RMS_SHAPES))
EXPANDED_SHAPES = list(dict.fromkeys(SHAPES + MORE_SHAPES))


def make_inputs(shape, cur_dtype, device):
    t, d, activation, is_rms_norm, has_weight, has_bias, residual_mode = shape
    generator = torch.Generator(device=device).manual_seed(2026)

    def randn(size, dtype=cur_dtype):
        return torch.randn(
            size, generator=generator, device=device, dtype=torch.float32
        ).to(dtype)

    residual = None
    if residual_mode in ("input", "fp32"):
        residual = randn(
            (t, d),
            torch.float32 if residual_mode == "fp32" else cur_dtype,
        )
    kwargs = dict(
        x=randn((t, d)),
        g=randn((t, d)),
        weight=randn((d,)) if has_weight else None,
        bias=randn((d,)) if has_bias else None,
        activation=activation,
        eps=1e-5,
        residual=residual,
        # The upstream default out_dtype=None overwrites x. An explicit
        # dtype keeps inputs identical across reference/candidate calls and
        # repeated timing iterations without charging a clone to either op.
        out_dtype=cur_dtype,
        residual_dtype=(
            torch.float32 if residual_mode == "save_fp32" else None
        ),
        is_rms_norm=is_rms_norm,
    )
    return kwargs


# ---------------------------------------------------------------------------
# Tolerances and case helpers
# ---------------------------------------------------------------------------

CORRECTNESS_SHAPES = SHAPES if conftest.QUICK_MODE else EXPANDED_SHAPES
# FP32 intermediates are rounded to the output dtype. The low-precision
# relative budgets are about one dtype epsilon (fp16: 2^-10, bf16: 2^-7).
# A small absolute floor covers cancellation in mixed-dtype LayerNorm rows.
_TOLERANCES = {
    torch.float16: dict(atol=2e-5, rtol=1e-3),
    torch.bfloat16: dict(atol=2e-5, rtol=8e-3),
    torch.float32: dict(atol=1e-6, rtol=1e-5),
}


def _case(
    shape,
    dtype,
    *,
    has_weight=True,
    has_bias=True,
    has_residual=False,
    residual_input_dtype=None,
    **kwargs,
):
    generator = torch.Generator(device=flaggems_sglang.device).manual_seed(42)

    def randn(shape, output_dtype=dtype):
        return torch.randn(
            shape,
            device=flaggems_sglang.device,
            dtype=torch.float32,
            generator=generator,
        ).to(output_dtype)

    return dict(
        x=randn(shape),
        g=randn(shape),
        weight=randn((shape[1],)) if has_weight else None,
        bias=randn((shape[1],)) if has_bias else None,
        residual=(
            randn(shape, residual_input_dtype or dtype)
            if has_residual
            else None
        ),
        **kwargs,
    )


def _assert_contract(result, case):
    assert isinstance(result, tuple) and len(result) == 4
    y, mean, rstd, residual_out = result
    x = case["x"]
    assert y.shape == x.shape
    assert y.dtype == (case.get("out_dtype") or x.dtype)
    assert (y is x) == (case.get("out_dtype") is None)
    assert (y.data_ptr() == x.data_ptr()) == (case.get("out_dtype") is None)
    if case.get("is_rms_norm", False):
        assert mean is None
    else:
        assert mean.shape == (x.shape[0],)
        assert mean.dtype == torch.float32
    assert rstd.shape == (x.shape[0],)
    assert rstd.dtype == torch.float32

    residual = case.get("residual")
    residual_dtype = (
        residual.dtype if residual is not None else case.get("residual_dtype")
    )
    needs_buffer = residual is not None or (
        residual_dtype is not None and residual_dtype != x.dtype
    )
    assert residual_out.shape == x.shape
    assert residual_out.dtype == (residual_dtype if needs_buffer else x.dtype)
    assert (residual_out is x) == (not needs_buffer)
    assert (residual_out.data_ptr() == x.data_ptr()) == (not needs_buffer)
    if residual is not None:
        assert residual_out.data_ptr() != residual.data_ptr()
    for tensor in result:
        if tensor is not None:
            assert tensor.device == x.device


def _check_case(case, *, equal_nan=False):
    check = case.pop("check", None)
    # Separate the implementations' inputs, preserving exact object aliases.
    reference_case = {}
    clones = {}
    for key, value in case.items():
        if isinstance(value, torch.Tensor):
            if id(value) not in clones:
                clones[id(value)] = value.clone()
            reference_case[key] = clones[id(value)]
        else:
            reference_case[key] = value
    snapshots = {
        key: value.clone()
        for key, value in case.items()
        if isinstance(value, torch.Tensor)
    }
    reference = get_reference("layer_norm_gated_fwd")
    expected = reference(**reference_case)
    candidate = get_candidate("layer_norm_gated_fwd", reference=reference)
    actual = candidate(**case)
    if check is not None:
        check(actual, expected)
        return actual
    _assert_contract(expected, reference_case)
    _assert_contract(actual, case)
    for result, target in zip(actual, expected):
        if target is None:
            assert result is None
        else:
            torch.testing.assert_close(
                result,
                target,
                equal_nan=equal_nan,
                **_TOLERANCES[target.dtype],
            )
    for key, original in snapshots.items():
        # In-place output also updates an input that is exactly x itself.
        if case.get("out_dtype") is not None or case[key] is not case["x"]:
            torch.testing.assert_close(
                case[key], original, atol=0, rtol=0, equal_nan=equal_nan
            )
    return actual


def _set_gate_values(case, values):
    gate = case["g"]
    pattern = torch.tensor(values, dtype=gate.dtype, device=gate.device)
    repeats = (gate.numel() + pattern.numel() - 1) // pattern.numel()
    gate.copy_(pattern.repeat(repeats)[: gate.numel()].view_as(gate))


def _sigmoid_overflow_gates():
    # Adjacent FP32 values around the last finite exp(-g).
    center = torch.tensor(-88.72283, dtype=torch.float32, device="cpu")
    negative_inf = torch.tensor(
        float("-inf"), dtype=torch.float32, device="cpu"
    )
    lower = torch.nextafter(center, negative_inf)
    upper = torch.nextafter(center, -negative_inf)
    return torch.stack(
        (
            torch.nextafter(lower, negative_inf),
            lower,
            center,
            upper,
            torch.nextafter(upper, -negative_inf),
        )
    ).tolist()


def _check_guarded_case(case, offsets, *, suffix=19):
    # Pass the actual shifted views to the operator, and verify both guards.
    guards = []
    for name, offset in offsets.items():
        tensor = case[name]
        if tensor is None:
            continue
        end = offset + tensor.numel()
        storage = torch.full(
            (end + suffix,), 3.25, dtype=tensor.dtype, device=tensor.device
        )
        view = storage[offset:end].view_as(tensor)
        view.copy_(tensor)
        assert view.is_contiguous() and view.storage_offset() == offset
        case[name] = view
        for guard in (storage[:offset], storage[end:]):
            guards.append((guard, guard.clone()))
    _check_case(case)
    for guard, original in guards:
        torch.testing.assert_close(guard, original, atol=0, rtol=0)


def _shape_id(shape):
    t, d, activation, rms, weight, bias, residual = shape
    norm = "rms" if rms else "ln"
    return (
        f"t{t}-d{d}-{activation}-{norm}"
        f"-w{int(weight)}-b{int(bias)}-{residual}"
    )


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------


_CASE_FACTORIES = [
    (
        lambda shape=shape, dtype=dtype: make_inputs(
            shape, dtype, flaggems_sglang.device
        )
    )
    for shape in CORRECTNESS_SHAPES
    for dtype in DTYPES
]


@_requires_gpu
@pytest.mark.parametrize("case_idx", range(len(_CASE_FACTORIES)))
def test_layer_norm_gated_fwd(case_idx):
    # Keep the benchmark's inputs and explicit output dtype.
    _check_case(_CASE_FACTORIES[case_idx]())


@_requires_gpu
@pytest.mark.parametrize(
    "shape,dtype,overrides,offset",
    (
        pytest.param(
            (129, 512, "sigmoid", True, True, False, "none"),
            torch.float16,
            dict(out_dtype=None),
            16,
            id="inplace-aligned",
        ),
        pytest.param(
            (37, 513, "swish", False, True, True, "fp32"),
            torch.bfloat16,
            dict(out_dtype=None, residual_dtype=torch.float16),
            3,
            id="inplace-mixed-residual",
        ),
        pytest.param(
            (37, 128, "swish", False, True, True, "save_fp32"),
            torch.float32,
            dict(out_dtype=torch.float16, residual_dtype=torch.bfloat16),
            5,
            id="cross-dtype-saved-input",
        ),
    ),
)
def test_layer_norm_gated_fwd_contract(shape, dtype, overrides, offset):
    # Benchmark inputs do not exercise in-place output, cross-dtype output,
    # unaligned views or conflicting residual_dtype requests. Combine these
    # with zero/constant/low-variance rows in three representative cases.
    case = make_inputs(shape, dtype, flaggems_sglang.device)
    case.update(overrides, eps=1e-6)
    case["x"][0].zero_()
    case["x"][1].fill_(0.25)
    case["x"][2].copy_((0.25 + 1e-3 * case["x"][2].float()).to(dtype))
    if case["residual"] is not None:
        case["residual"][:3].zero_()
        for name in ("g", "weight", "bias"):
            case[name] = case[name].float()
    _check_guarded_case(
        case,
        {name: offset for name in ("x", "g", "weight", "bias", "residual")},
    )


@_requires_gpu
@pytest.mark.parametrize("activation", ("sigmoid", "swish", "silu"))
def test_layer_norm_gated_fwd_gate_extremes(activation):
    # FP32 gates/output and a large affine scale expose flushed subnormals.
    # One pattern also covers finite extremes, NaN/Inf and the exp boundary.
    case = _case(
        (7, 769),
        torch.float32,
        has_bias=False,
        is_rms_norm=True,
        activation=activation,
        out_dtype=torch.float32,
    )
    case["x"].fill_(1.0)
    case["weight"].fill_(1e35)
    _set_gate_values(
        case,
        (
            *_sigmoid_overflow_gates(),
            -100.0,
            -90.0,
            -88.0,
            -88.5,
            -87.2,
            -87.4,
            -20.0,
            -1.0,
            0.0,
            1.0,
            20.0,
            90.0,
            100.0,
            float("nan"),
            float("-inf"),
            float("inf"),
        ),
    )
    _check_case(case, equal_nan=True)


@_requires_gpu
@pytest.mark.parametrize(
    "dtype", (torch.float16, torch.bfloat16), ids=("fp16", "bf16")
)
def test_layer_norm_gated_fwd_half_gate_extremes(dtype):
    case = _case(
        (129, 512),
        dtype,
        has_bias=False,
        is_rms_norm=True,
        activation="sigmoid",
        eps=1e-8,
        out_dtype=dtype,
    )
    case["x"][0].zero_()
    case["x"][1].fill_(0.25)
    case["x"][2].fill_(1e4)
    case["x"][-1].fill_(0.25)
    _set_gate_values(
        case,
        (
            -100.0,
            -20.0,
            -1.0,
            0.0,
            1.0,
            20.0,
            100.0,
            float("nan"),
            float("-inf"),
            float("inf"),
        ),
    )
    _check_case(case, equal_nan=True)


@_requires_gpu
@pytest.mark.parametrize(
    "shape,dtype,is_rms_norm",
    (
        pytest.param((512, 513), torch.float16, True, id="fp16-rms-d513"),
        pytest.param((513, 769), torch.bfloat16, False, id="bf16-ln-d769"),
    ),
)
def test_layer_norm_gated_fwd_odd_width_half(shape, dtype, is_rms_norm):
    # Check odd-width rows with a small epsilon and low-variance inputs.
    case = _case(
        shape,
        dtype,
        has_bias=not is_rms_norm,
        has_residual=not is_rms_norm,
        residual_input_dtype=torch.float32,
        is_rms_norm=is_rms_norm,
        activation="sigmoid" if is_rms_norm else "silu",
        eps=1e-8,
        out_dtype=torch.float32 if is_rms_norm else None,
    )
    case["x"][0].zero_()
    case["x"][1].fill_(0.25)
    case["x"][2].copy_((0.25 + 1e-3 * case["x"][2].float()).to(dtype))
    case["x"][-1].fill_(0.25)
    if case["residual"] is not None:
        case["residual"][:3].zero_()
        case["residual"][-1].zero_()
        for name in ("g", "weight", "bias"):
            case[name] = case[name].float()
    _check_guarded_case(
        case, {name: 17 for name in ("x", "g", "weight", "bias", "residual")}
    )


@_requires_gpu
@pytest.mark.parametrize(
    "mode", ("upper-row-boundary", "mixed-dtype", "unaligned", "gate-alias")
)
def test_layer_norm_gated_fwd_rms_fallback(mode):
    rows = 4097 if mode == "upper-row-boundary" else 129
    dtype = torch.float16 if mode == "mixed-dtype" else torch.bfloat16
    case = _case(
        (rows, 512),
        dtype,
        has_bias=False,
        is_rms_norm=True,
        activation="sigmoid",
        out_dtype=None if mode == "gate-alias" else dtype,
    )
    if mode == "mixed-dtype":
        case["g"] = case["g"].float()
        case["weight"] = case["weight"].float()
    if mode == "unaligned":
        _check_guarded_case(case, dict(g=1, weight=1))
    else:
        if mode == "gate-alias":
            case["g"] = case["x"]
        _check_case(case)


@_requires_gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: str(dtype)[6:])
def test_layer_norm_gated_fwd_feature_width_limit(dtype):
    width = 65536 // torch.empty((), dtype=dtype).element_size()
    _check_case(_case((1, width), dtype, has_bias=False, is_rms_norm=True))


@_requires_gpu
@pytest.mark.parametrize("rows", (511, 513))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_layer_norm_gated_fwd_row_tile_boundary(rows, dtype):
    case = _case(
        (rows, 512),
        dtype,
        has_bias=False,
        is_rms_norm=True,
        activation="sigmoid",
        out_dtype=dtype,
    )
    _check_case(case)


@_requires_gpu
@pytest.mark.parametrize(
    "shape,dtype,out_dtype,offset",
    (
        ((129, 64), torch.float32, None, 16),
        ((3073, 128), torch.bfloat16, torch.bfloat16, 16),
        ((128, 513), torch.float16, None, 16),
        ((512, 2048), torch.float16, torch.float32, 16),
        ((1, 4096), torch.bfloat16, None, 16),
        ((128, 2048), torch.float16, None, 1),
    ),
)
def test_layer_norm_gated_fwd_expanded_rms_contract(
    shape, dtype, out_dtype, offset
):
    case = _case(
        shape,
        dtype,
        has_bias=False,
        is_rms_norm=True,
        activation="sigmoid",
        out_dtype=out_dtype,
        eps=1e-8,
    )
    case["x"][0].zero_()
    if shape[0] > 1:
        case["x"][-1].fill_(0.25)
    _check_guarded_case(case, dict(x=offset, g=offset, weight=offset))


@_requires_gpu
@pytest.mark.parametrize(
    "shape",
    (
        (513, 64),
        (1023, 64),
        (1025, 64),
        (2047, 64),
        (2049, 64),
        (2047, 128),
        (2049, 128),
        (2049, 256),
        (2049, 512),
    ),
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_layer_norm_gated_fwd_packed_rows_guarded(shape, dtype):
    case = _case(
        shape,
        dtype,
        has_bias=False,
        is_rms_norm=True,
        activation="sigmoid",
        out_dtype=None,
        eps=1e-8,
    )
    case["x"][0].zero_()
    case["x"][-1].fill_(0.25)
    _check_guarded_case(case, dict(x=16, g=16, weight=16))


@_requires_gpu
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_layer_norm_gated_fwd_unaligned_odd_layernorm(dtype):
    # A contiguous odd-width view has differently aligned row starts.
    case = _case(
        (128, 513),
        dtype,
        has_weight=False,
        has_bias=False,
        is_rms_norm=False,
        activation="silu",
        out_dtype=None,
        eps=1e-8,
    )
    case["x"][0].fill_(0.25)
    case["x"][-1].zero_()
    _check_guarded_case(case, dict(x=1, g=1))


@_requires_gpu
@pytest.mark.parametrize("shape", ((3, 7), (37, 127)))
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("is_rms_norm", (False, True))
def test_layer_norm_gated_fwd_small_odd_width(shape, dtype, is_rms_norm):
    case = _case(
        shape,
        dtype,
        has_bias=True,
        has_residual=True,
        is_rms_norm=is_rms_norm,
        activation="silu",
        out_dtype=dtype,
    )
    _check_case(case)

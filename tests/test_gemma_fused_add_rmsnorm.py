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

"""Correctness test for activation_norm/gemma_fused_add_rmsnorm."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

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

_EPS = 1e-6


def _case(shape, dtype=torch.bfloat16, seed=0):
    g = create_generator(cfg.device, seed=seed)
    n = shape[-1]
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device randn rejects a CPU generator; draw on CPU then move.
        x = (
            torch.randn(*shape, dtype=torch.float32, device="cpu", generator=g)
            .to(dtype)
            .to(cfg.device)
        )
        residual = (
            torch.randn(*shape, dtype=torch.float32, device="cpu", generator=g)
            .to(dtype)
            .to(cfg.device)
        )
        weight = (
            (
                0.5
                * torch.randn(
                    n, dtype=torch.float32, device="cpu", generator=g
                )
            )
            .to(dtype)
            .to(cfg.device)
        )
    else:
        x = torch.randn(
            *shape, dtype=torch.float32, device=cfg.device, generator=g
        ).to(dtype)
        residual = torch.randn(
            *shape, dtype=torch.float32, device=cfg.device, generator=g
        ).to(dtype)
        weight = (
            0.5
            * torch.randn(
                n, dtype=torch.float32, device=cfg.device, generator=g
            )
        ).to(dtype)
    return dict(x=x, residual=residual, weight=weight, eps=_EPS, check=_check)


def _check(actual, expected):
    a_out, a_res = actual
    e_out, e_res = expected
    assert_close(a_out, e_out)
    assert_close(a_res, e_res)


_CASE_FACTORIES = [
    lambda: _case((7, 128)),
    lambda: _case((83, 1024)),
    lambda: _case((4, 32, 2048)),
    lambda: _case((48, 3072), dtype=torch.float16),
] + [
    (lambda m, n: lambda: _case((m, n)))(m, n)
    for m in (1, 8, 64, 512, 4096)
    for n in (1024, 4096, 8192)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.gemma_fused_add_rmsnorm
def test_gemma_fused_add_rmsnorm(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("gemma_fused_add_rmsnorm")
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
            "gemma_fused_add_rmsnorm", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "activation_norm/gemma_fused_add_rmsnorm ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "activation_norm/gemma_fused_add_rmsnorm not yet implemented"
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


# ---------------------------------------------------------------------------
# Kunlunxin precision contract for the residual-add branch (#10819)
# ---------------------------------------------------------------------------


def _plugin_reference(x, residual, weight, eps):
    """sglang-plugin-FL ``gemma_rms_norm_torch`` semantics: the residual add
    happens in the input dtype before the fp32 normalization.  The residual
    writeback must match bit-exactly; the normalized output may differ by at
    most one bf16 ULP due to fp32 variance reduction ordering.
    """
    orig_dtype = x.dtype
    s = x + residual
    sf = s.to(torch.float32)
    var = (sf * sf).mean(dim=-1, keepdim=True)
    out = sf * torch.rsqrt(var + eps) * (1.0 + weight.to(torch.float32))
    return out.to(orig_dtype), s


@pytest.mark.skipif(
    flaggems_sglang.vendor_name != "kunlunxin",
    reason="Kunlunxin precision contract regression (#10819)",
)
@pytest.mark.gemma_fused_add_rmsnorm
def test_gemma_fused_add_rmsnorm_precision_contract():
    reference = get_reference("gemma_fused_add_rmsnorm")
    candidate = get_candidate("gemma_fused_add_rmsnorm", reference=reference)
    eps = 1e-6
    dev = cfg.device

    def _run(x, residual, weight):
        out, res = candidate(x, residual, weight, eps)
        ref_out, ref_res = _plugin_reference(x, residual, weight, eps)
        # Residual writeback: BF16/FP16 add rounding must be ties-to-even and
        # bit-exact against the reference.
        assert torch.equal(
            res, ref_res
        ), "residual writeback differs from reference"
        # Normalized output: allow at most the fp32 variance ULP difference
        # (<= 1 low-precision ULP for the checked magnitudes).
        ulp = torch.finfo(out.dtype).eps
        torch.testing.assert_close(
            out.to(torch.float32),
            ref_out.to(torch.float32),
            atol=ulp,
            rtol=ulp,
        )

    x = torch.ones((1, 2048), device=dev, dtype=torch.bfloat16)
    w0 = torch.zeros_like(x[0])
    # 1) wide residual sum: 1 + 1/256 is a BF16 tie (RNE -> 1.0).
    _run(
        x,
        x.new_tensor([1 / 256, 1 / 128]).repeat(1, 1024),
        w0,
    )
    # 2) residual writeback on a BF16 tie value.
    _run(
        torch.full_like(x, -0.03369140625),
        torch.full_like(x, -0.0091552734375),
        w0,
    )
    # 3) zero residual on the issue's seed-0 row 2 input (variance precision).
    g = torch.Generator().manual_seed(0)
    rows = torch.randn(128, 2048, generator=g)
    w = (0.5 * torch.randn(2048, generator=g)).bfloat16().to(dev)
    a = rows[2:3].bfloat16().to(dev)
    zero = torch.zeros_like(a)
    out, res = candidate(a, zero, w, eps)
    ref_out, ref_res = _plugin_reference(a, zero, w, eps)
    assert torch.equal(res, ref_res)
    torch.testing.assert_close(
        out.to(torch.float32),
        ref_out.to(torch.float32),
        atol=torch.finfo(out.dtype).eps,
        rtol=torch.finfo(out.dtype).eps,
    )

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

"""Correctness test for linear-attn/packed decode gated delta rule."""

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
    torch.bfloat16: dict(atol=2e-2, rtol=2e-2),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
}
_DEFAULT_TOLERANCE = dict(atol=2e-2, rtol=2e-2)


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
# Cases
# ---------------------------------------------------------------------------


def _check(actual, expected):
    # actual/expected are (out, state).
    assert_close(actual[0], expected[0])
    assert_close(actual[1], expected[1])


def _case(
    B,
    HV,
    H,
    K,
    V,
    num_slots=8,
    use_qk_l2norm_in_kernel=False,
    seed=0,
):
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device RNG rejects a CPU generator in this torch_gcu build.
        g = torch.Generator(device=cfg.device).manual_seed(seed)
    else:
        g = create_generator(cfg.device, seed=seed)
    qk = H * K
    mixed_qkv = (
        torch.randn(B, 2 * qk + HV * V, device=cfg.device, generator=g) * 0.3
    ).to(torch.bfloat16)
    a = torch.randn(B, HV, device=cfg.device, generator=g).to(torch.bfloat16)
    b = torch.randn(B, HV, device=cfg.device, generator=g).to(torch.bfloat16)
    A_log = torch.randn(HV, device=cfg.device, generator=g)
    dt_bias = torch.randn(HV, device=cfg.device, generator=g)
    initial_state = (
        torch.randn(num_slots, HV, V, K, device=cfg.device, generator=g) * 0.1
    )
    out = torch.zeros(B, 1, HV, V, device=cfg.device, dtype=torch.bfloat16)
    # Only a negative slot (PAD_SLOT_ID) is padding; slot 0 is a real state
    # slot, as in SGLang's kernel. Map batch rows to distinct slots starting
    # at 0 and pad the last row with -1 to exercise the padding branch.
    slots = list(range(0, B))
    if B >= 2:
        slots[-1] = -1
    ssm_state_indices = torch.tensor(
        slots, device=cfg.device, dtype=torch.int32
    )
    scale = K**-0.5
    return dict(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(4, 4, 2, 128, 128),
    lambda: _case(8, 4, 4, 128, 128, num_slots=16, seed=1),
    lambda: _case(2, 8, 8, 64, 64, use_qk_l2norm_in_kernel=True, seed=2),
    lambda: _case(16, 2, 2, 128, 128, num_slots=32, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.fused_recurrent_gated_delta_rule_packed_decode
def test_fused_recurrent_gated_delta_rule_packed_decode(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("fused_recurrent_gated_delta_rule_packed_decode")
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    # The candidate mutates `initial_state`/`out` in place, so the reference
    # must see its own copies: the reference already clones internally, and we
    # re-fetch fresh buffers for the candidate below.
    ref_kwargs = dict(kwargs)
    expected = reference(**ref_kwargs)

    # Operator under test
    try:
        candidate = get_candidate(
            "fused_recurrent_gated_delta_rule_packed_decode",
            reference=reference,
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("linear-attn/packed decode ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("linear-attn/packed decode not yet implemented")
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

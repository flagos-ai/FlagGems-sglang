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

"""Correctness test for linear-attn/chunk_gated_delta_rule_fwd."""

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
    act_o = actual[0] if isinstance(actual, (tuple, list)) else actual
    exp_o = expected[0] if isinstance(expected, (tuple, list)) else expected
    assert_close(act_o, exp_o)
    if isinstance(expected, (tuple, list)) and len(expected) > 1:
        exp_s = expected[1]
        act_s = actual[1]
        if isinstance(exp_s, torch.Tensor):
            # final_state is fp32 but accumulated from bf16 inputs, so hold it
            # to the bf16 tolerance rather than the fp32 default.
            assert_close(act_s, exp_s, atol=2e-2, rtol=2e-2)


def _case(
    B,
    T,
    H,
    K,
    V,
    use_qk_l2norm_in_kernel=True,
    output_final_state=False,
    seed=0,
):
    g = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # GCU randn/rand reject a CPU generator on device tensors; draw on CPU.
        q = (
            torch.randn(
                B, T, H, K, dtype=torch.float32, device="cpu", generator=g
            )
            .to(torch.bfloat16)
            .to(cfg.device)
        )
        k = (
            torch.randn(
                B, T, H, K, dtype=torch.float32, device="cpu", generator=g
            )
            .to(torch.bfloat16)
            .to(cfg.device)
        )
        v = (
            torch.randn(
                B, T, H, V, dtype=torch.float32, device="cpu", generator=g
            )
            .to(torch.bfloat16)
            .to(cfg.device)
        )
        u = torch.rand(
            B, T, H, dtype=torch.float32, device="cpu", generator=g
        ).to(cfg.device)
        gate = torch.nn.functional.logsigmoid(u)
        beta = torch.rand(
            B, T, H, dtype=torch.float32, device="cpu", generator=g
        ).to(cfg.device)
        return dict(
            q=q,
            k=k,
            v=v,
            g=gate,
            beta=beta,
            scale=K**-0.5,
            initial_state=None,
            output_final_state=output_final_state,
            cu_seqlens=None,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            check=_check,
        )
    q = torch.randn(B, T, H, K, device=cfg.device, generator=g).to(
        torch.bfloat16
    )
    k = torch.randn(B, T, H, K, device=cfg.device, generator=g).to(
        torch.bfloat16
    )
    v = torch.randn(B, T, H, V, device=cfg.device, generator=g).to(
        torch.bfloat16
    )
    # g is logsigmoid(u), matching the operator's own data generation, so the
    # decay horizon segmentation the kernel relies on stays valid.
    u = torch.rand(B, T, H, device=cfg.device, generator=g)
    gate = torch.nn.functional.logsigmoid(u)
    beta = torch.rand(B, T, H, device=cfg.device, generator=g)
    scale = K**-0.5
    return dict(
        q=q,
        k=k,
        v=v,
        g=gate,
        beta=beta,
        scale=scale,
        initial_state=None,
        output_final_state=output_final_state,
        cu_seqlens=None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1, 64, 4, 128, 128),
    lambda: _case(2, 128, 4, 128, 128, seed=1),
    lambda: _case(2, 256, 2, 128, 128, output_final_state=True, seed=2),
    lambda: _case(1, 512, 8, 64, 64, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.chunk_gated_delta_rule_fwd
def test_chunk_gated_delta_rule_fwd(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("chunk_gated_delta_rule_fwd")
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
            "chunk_gated_delta_rule_fwd", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "linear-attn/chunk_gated_delta_rule_fwd ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "linear-attn/chunk_gated_delta_rule_fwd not yet implemented"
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


@pytest.mark.chunk_gated_delta_rule_fwd
@pytest.mark.parametrize("batch,tokens", [(2, 2048), (1, 4096)])
def test_gfx1201_long_prefill_reference(batch, tokens, monkeypatch):
    """Exercise the RDNA4 factor path and compare output and recurrent state."""
    if flaggems_sglang.vendor_name != "amd":
        pytest.skip("gfx1201 specialization")
    props = torch.cuda.get_device_properties(torch.device(cfg.device))
    if props.gcnArchName.split(":", 1)[0] != "gfx1201":
        pytest.skip("gfx1201 specialization")

    from flaggems_sglang.runtime.backend._amd.rdna4.ops import (
        chunk_gated_delta_rule_fwd as rdna4,
    )

    candidate = flaggems_sglang.chunk_gated_delta_rule_fwd
    assert candidate is rdna4.chunk_gated_delta_rule_fwd
    selected_tiles = []
    prepare = rdna4._prepare_qk_factors

    def observe(q, k, v):
        """Record which tile the real factor preparation selected."""
        factors = prepare(q, k, v)
        assert factors is not None
        selected_tiles.append(factors[2])
        return factors

    monkeypatch.setattr(rdna4, "_prepare_qk_factors", observe)
    kwargs = _case(batch, tokens, 16, 128, 128, output_final_state=True)
    kwargs.pop("check")
    out, state = candidate(**kwargs)
    assert selected_tiles == [32]
    assert out.shape == (batch, tokens, 16, 128)
    assert state.shape == (batch, 16, 128, 128)
    assert state.dtype == torch.float32

    # Heads are independent. Check both boundary heads over the entire
    # sequence to keep the sequential PyTorch reference affordable.
    head_ids = [0, 15]
    ref_kwargs = dict(kwargs)
    for name in ("q", "k", "v", "g", "beta"):
        ref_kwargs[name] = kwargs[name][:, :, head_ids].cpu()
    expected_out, expected_state = get_reference("chunk_gated_delta_rule_fwd")(
        **ref_kwargs
    )
    _check(
        (out[:, :, head_ids].cpu(), state[:, head_ids].cpu()),
        (expected_out, expected_state),
    )

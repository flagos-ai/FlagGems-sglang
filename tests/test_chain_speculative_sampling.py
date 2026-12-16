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

"""Correctness test for sampling_grammar/chain_speculative_sampling."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

# ---------------------------------------------------------------------------
# Tolerance helper (from kernel-comp-baseline/harness/correctness.py)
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


# ---------------------------------------------------------------------------
# Cases (from kernel-comp-baseline/problems/sampling_grammar/chain_speculative_sampling/cases.py)
# ---------------------------------------------------------------------------


def _case(B, S, V, seed=0):
    g = create_generator(flaggems_sglang.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device RNG rejects a CPU generator; draw on CPU then move.
        rng_device = "cpu"
    else:
        rng_device = flaggems_sglang.device

    candidates = torch.randint(
        0,
        V,
        (B, S),
        dtype=torch.int32,
        device=rng_device,
        generator=g,
    )
    retrive_index = torch.arange(
        B * S, dtype=torch.int64, device=flaggems_sglang.device
    ).reshape(B, S)
    uniform_samples = torch.rand(B, S - 1, generator=g, device=rng_device)
    uniform_samples_for_final_sampling = torch.rand(
        B, generator=g, device=rng_device
    )

    target_logits = torch.randn(B, S, V, generator=g, device=rng_device)
    draft_logits = torch.randn(B, S - 1, V, generator=g, device=rng_device)
    if flaggems_sglang.vendor_name == "enflame":
        candidates = candidates.to(flaggems_sglang.device)
        uniform_samples = uniform_samples.to(flaggems_sglang.device)
        uniform_samples_for_final_sampling = (
            uniform_samples_for_final_sampling.to(flaggems_sglang.device)
        )
        target_logits = target_logits.to(flaggems_sglang.device)
        draft_logits = draft_logits.to(flaggems_sglang.device)
    target_probs = torch.softmax(target_logits, dim=-1)
    draft_probs = torch.softmax(draft_logits, dim=-1)

    return dict(
        candidates=candidates,
        retrive_index=retrive_index,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
        target_probs=target_probs,
        draft_probs=draft_probs,
        # Precomputed here (not derived via .item() inside baseline/solution)
        # since retrive_index = arange(B*S) makes it exact, and a host sync
        # inside the timed function breaks CUDA-graph capture in bench.py.
        num_slots=B * S,
        check=_bonus_check(
            target_probs, draft_probs, uniform_samples_for_final_sampling, S
        ),
    )


# Ties in the inverse-CDF comparison move the threshold by a couple of ULPs
# of CDF mass: the kernel's float32 reduce and torch's pairwise sum were
# measured to differ by up to 2 ULPs on these cases, and the running CDF adds
# its own rounding. 4 ULPs gives headroom while still rejecting a token that
# missed its bucket by one entry (entries are far wider than 4 ULPs apart).
_CDF_ULPS = 4


def _bonus_check(target_probs, draft_probs, final_uniform, steps):
    """Build the case checker, closing over the sampling distributions.

    Accepted positions hold draft tokens copied verbatim and must match the
    reference exactly, as must the accept counts and slot indices. The bonus
    token is sampled by inverse CDF, and its comparison can flip on a tie:
    the kernel accumulates the CDF in float32 with its own float32 total,
    while the reference uses ``torch.cumsum`` and ``Tensor.sum``. The two
    totals differ by around one ULP (float32 softmax rows sum to 1 only
    approximately, so the parallel reduce and the pairwise sum disagree), and
    when ``coin * sum`` falls inside the mass of the sampled token, the
    kernel lands on a neighbouring entry -- sometimes several entries away,
    since the residual has long runs of exactly zero mass (over 16000 of the
    32000 entries for the failing row). This needs a wide vocabulary and a
    total that is not exactly 1, which is why it only shows up on the
    ``V=32000`` cases and never on the small ones.

    Rather than pinning the kernel to one particular float32 summation
    order, accept any token resulting from the first CDF entry above the
    reference threshold once that threshold is allowed to move by
    ``_CDF_ULPS`` ULPs.
    """
    eps = torch.finfo(torch.float32).eps

    def check(actual, expected):
        a_pred, a_idx, a_num = actual
        e_pred, e_idx, e_num = expected
        assert torch.equal(a_idx, e_idx), "accept_index mismatch"
        assert torch.equal(a_num, e_num), "accept_token_num mismatch"

        rows = torch.arange(a_idx.shape[0], device=a_idx.device)
        slots = a_idx[rows, a_num.long()]
        keep = torch.ones_like(a_pred, dtype=torch.bool)
        keep[slots] = False
        assert torch.equal(a_pred[keep], e_pred[keep]), "predicts mismatch"

        tol = _CDF_ULPS * eps
        for b in (a_pred[slots] != e_pred[slots]).nonzero().flatten().tolist():
            row = int(a_num[b])
            if row == steps - 1:
                val = target_probs[b, row]
            else:
                val = (
                    target_probs[b, row]
                    - torch.nan_to_num(draft_probs[b, row], nan=0.0)
                ).clamp(min=0.0)
            cdf = torch.cumsum(val, dim=0)
            thr = final_uniform[b] * val.sum()
            # The kernel's own float32 total may sit within a few ULPs of
            # `val.sum()`, moving its threshold by up to `slack`.
            slack = tol * float(val.sum())
            token = int(a_pred[slots[b]])
            picked_high = bool(cdf[token] > thr - slack)
            picked_low = token == 0 or bool(cdf[token - 1] <= thr + slack)
            assert picked_high and picked_low, (
                f"row {b}: bonus token {token} is not a valid inverse-CDF "
                f"sample for threshold {float(thr):.9g} "
                f"(cdf[{token - 1}]={float(cdf[token - 1]):.9g}, "
                f"cdf[{token}]={float(cdf[token]):.9g}, "
                f"reference picked {int(e_pred[slots[b]])})"
            )

    return check


_CASE_FACTORIES = [
    lambda: _case(4, 5, 32, seed=0),
    lambda: _case(4, 5, 32, seed=1),
    lambda: _case(8, 8, 128, seed=2),
    lambda: _case(2, 3, 16, seed=3),
]
_CASE_FACTORIES += [
    (lambda b=b: _case(b, 4, 32000, seed=0)) for b in (1, 8, 64, 512, 4096)
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.chain_speculative_sampling
def test_chain_speculative_sampling(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("chain_speculative_sampling")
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
            "chain_speculative_sampling", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip(
            "sampling_grammar/chain_speculative_sampling ops module not found"
        )
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip(
            "sampling_grammar/chain_speculative_sampling not yet implemented"
        )
        return

    # Compare
    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        assert_close(actual, expected)
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if a is None and e is None:
                continue
            if isinstance(e, torch.Tensor):
                assert_close(a, e)
    # Restore check for reuse
    if check is not None:
        case["check"] = check

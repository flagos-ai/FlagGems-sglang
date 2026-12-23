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

"""Correctness test for moe/topk."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

_ATOL_W = 1e-5  # topk_weights fp32
_ATOL_S = 1e-6  # scores fp32


def _check(actual, expected):
    tw_a, tid_a, sc_a = actual
    tw_e, tid_e, sc_e = expected

    torch.testing.assert_close(
        sc_a.float(), sc_e.float(), atol=_ATOL_S, rtol=0
    )

    tid_a_sorted = tid_a.sort(-1).values
    tid_e_sorted = tid_e.sort(-1).values
    assert torch.all(tid_a_sorted == tid_e_sorted), "topk_ids mismatch"

    tw_a_sorted = tw_a.gather(1, tid_a.argsort(-1))
    tw_e_sorted = tw_e.gather(1, tid_e.argsort(-1))
    torch.testing.assert_close(
        tw_a_sorted.float(), tw_e_sorted.float(), atol=_ATOL_W, rtol=0
    )


def _case(
    num_tokens,
    num_experts=256,
    k=8,
    bias=True,
    renormalize=False,
    seed=0,
):
    g = create_generator(cfg.device, seed=seed)
    rng_device = (
        "cpu" if flaggems_sglang.vendor_name == "enflame" else cfg.device
    )
    hidden_states = torch.randn(
        num_tokens, 2048, device=rng_device, generator=g
    ).to(torch.bfloat16)
    gating_output = torch.randn(
        num_tokens, num_experts, device=rng_device, generator=g
    )
    correction_bias = (
        torch.randn(num_experts, device=rng_device, generator=g) * 0.1
        if bias
        else None
    )
    if flaggems_sglang.vendor_name == "enflame":
        hidden_states = hidden_states.to(cfg.device)
        gating_output = gating_output.to(cfg.device)
        if correction_bias is not None:
            correction_bias = correction_bias.to(cfg.device)
    return dict(
        hidden_states=hidden_states,
        gating_output=gating_output,
        correction_bias=correction_bias,
        topk=k,
        renormalize=renormalize,
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(20, bias=True, seed=0),
    lambda: _case(1, bias=False, seed=1),
    lambda: _case(64, k=4, bias=True, renormalize=True, seed=2),
    lambda: _case(512, num_experts=128, k=8, bias=True, seed=3),
    lambda: _case(
        37, num_experts=64, k=2, bias=False, renormalize=True, seed=4
    ),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.topk
def test_topk(case_idx):
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("topk")
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    expected = reference(**kwargs)

    try:
        candidate = get_candidate("topk", reference=reference)
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/topk ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("moe/topk not yet implemented")
        return

    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual.float(), expected.float())
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if isinstance(e, torch.Tensor):
                torch.testing.assert_close(a.float(), e.float())
    if check is not None:
        case["check"] = check

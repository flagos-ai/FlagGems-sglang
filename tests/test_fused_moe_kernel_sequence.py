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

"""Correctness test for moe/fused_moe_kernel_sequence."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

_ATOL_BF16 = 1.5e-2


def _assert_close(actual, expected):
    torch.testing.assert_close(
        actual.to(torch.float32),
        expected.to(torch.float32),
        atol=_ATOL_BF16,
        rtol=_ATOL_BF16,
    )


def _case(
    num_tokens,
    hidden=2048,
    inter=128,
    num_experts=256,
    topk=8,
    seed=0,
    float_ids=True,
):
    g = create_generator(cfg.device, seed=seed)
    rng_device = (
        "cpu" if flaggems_sglang.vendor_name == "enflame" else cfg.device
    )
    x = torch.randn(num_tokens, hidden, device=rng_device, generator=g).to(
        torch.bfloat16
    )
    w1 = (
        torch.randn(
            num_experts, 2 * inter, hidden, device=rng_device, generator=g
        )
        * hidden**-0.5
    ).to(torch.bfloat16)
    w2 = (
        torch.randn(num_experts, hidden, inter, device=rng_device, generator=g)
        * inter**-0.5
    ).to(torch.bfloat16)
    tw = torch.rand(num_tokens, topk, device=rng_device, generator=g)
    if float_ids:
        ti = torch.rand(num_tokens, topk, device=rng_device, generator=g)
    else:
        ti = torch.randint(
            0,
            num_experts,
            (num_tokens, topk),
            dtype=torch.int32,
            device=rng_device,
            generator=g,
        )
    if flaggems_sglang.vendor_name == "enflame":
        x = x.to(cfg.device)
        w1 = w1.to(cfg.device)
        w2 = w2.to(cfg.device)
        tw = tw.to(cfg.device)
        ti = ti.to(cfg.device)
    return dict(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=tw,
        topk_ids=ti,
        inplace=False,
        check=_assert_close,
    )


_CASE_FACTORIES = [
    lambda: _case(1, seed=0),
    lambda: _case(20, seed=1),
    lambda: _case(64, seed=2),
    lambda: _case(8, num_experts=64, topk=4, seed=3),
    lambda: _case(16, hidden=512, inter=64, seed=4, float_ids=False),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.fused_moe_kernel_sequence
def test_fused_moe_kernel_sequence(case_idx):
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("fused_moe_kernel_sequence")
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    expected = reference(**kwargs)

    try:
        candidate = get_candidate(
            "fused_moe_kernel_sequence", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("moe/fused_moe_kernel_sequence ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("fused_moe_kernel_sequence not yet implemented")
        return

    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        _assert_close(actual, expected)
    if check is not None:
        case["check"] = check

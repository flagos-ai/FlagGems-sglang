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

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.seqlens_expand_triton import (
    seqlens_expand_triton as original,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

_PERF_CASES = [
    (1, 8),
    (8, 8),
    (64, 8),
    (512, 8),
    (4096, 8),
    (8, 8192),
    (64, 1024),
    (64, 128),
    (512, 64),
    (8192, 8),
    (3072, 8),
    (769, 8),
]
_LEGACY_CASES = [
    (1, 8, 0),
    (9, 8, 1),
    (64, 8, 2),
    (257, 16, 3),
    *((n, 16, 7) for n in (1, 8, 64, 512, 4096)),
]
_BOUNDARY_CASES = [
    (15, 31),
    (16, 32),
    (17, 33),
    (63, 15),
    (64, 16),
    (65, 17),
    (127, 511),
    (128, 512),
    (129, 513),
    (3, 2047),
    (3, 2048),
    (3, 2049),
]


def _random_inputs(n, max_q, seed=0, short_kv=False):
    rng = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device sampling rejects a CPU generator; draw on CPU then move.
        q = torch.randint(
            1,
            max_q + 1,
            (n,),
            dtype=torch.int32,
            device=rng.device,
            generator=rng,
        ).to(cfg.device)
        kv = torch.randint(
            1, 8192, (n,), dtype=torch.int32, device=rng.device, generator=rng
        ).to(cfg.device)
    else:
        q = torch.randint(
            1,
            max_q + 1,
            (n,),
            dtype=torch.int32,
            device=cfg.device,
            generator=rng,
        )
        kv = torch.randint(
            1, 8192, (n,), dtype=torch.int32, device=cfg.device, generator=rng
        )
    if short_kv:
        kv[:: max(n // 4, 1)] = 0
    return q, kv


def _check(q, kv):
    total = int(q.sum().item())
    max_q = int(q.max().item())
    reference = get_reference("seqlens_expand_triton")
    candidate = get_candidate("seqlens_expand_triton", reference=reference)
    expected = reference(q, kv, total, max_q)
    baseline = original(q.contiguous(), kv.contiguous(), total, max_q)
    actual = candidate(q, kv, total, max_q)

    values = [
        max(k - length + 1 + t, 0)
        for length, k in zip(q.cpu().tolist(), kv.cpu().tolist())
        for t in range(length)
    ]
    oracle = torch.tensor(values, dtype=torch.int32)
    assert actual.device == q.device
    assert actual.shape == (total,)
    assert actual.dtype == torch.int32
    torch.testing.assert_close(expected.cpu(), oracle, rtol=0, atol=0)
    torch.testing.assert_close(baseline, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize("n,max_q", _PERF_CASES)
def test_seqlens_expand_triton_benchmark_inputs(n, max_q):
    _check(*_random_inputs(n, max_q))


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize("n,max_q,seed", _LEGACY_CASES)
def test_seqlens_expand_triton_legacy_inputs(n, max_q, seed):
    _check(*_random_inputs(n, max_q, seed, short_kv=True))


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize("n,max_q", _BOUNDARY_CASES)
def test_seqlens_expand_triton_boundaries(n, max_q):
    q, kv = _random_inputs(n, max_q, seed=13, short_kv=True)
    q[0] = max_q
    q[-1] = 1
    _check(q, kv)


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize(
    "q,kv",
    [
        ([1], [1]),
        ([3, 2], [13, 4]),
        ([3, 2], [1, 0]),
        ([0, 3, 0, 2, 0], [0, 1, 5, 4, 0]),
        ([1, 2, 3], [0, 0, 0]),
        ([3, 1, 2], [2**31 - 1, 2**31 - 1, 2**31 - 2]),
    ],
)
def test_seqlens_expand_triton_values(q, kv):
    _check(
        torch.tensor(q, dtype=torch.int32, device=cfg.device),
        torch.tensor(kv, dtype=torch.int32, device=cfg.device),
    )


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize("stride", [1, 2])
def test_seqlens_expand_triton_storage_offset(stride):
    q_base = torch.full((70,), 3, dtype=torch.int32, device=cfg.device)
    kv_base = torch.full((70,), 5, dtype=torch.int32, device=cfg.device)
    _check(q_base[1:67:stride], kv_base[1:67:stride])


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize("n", [0, 17])
def test_seqlens_expand_triton_empty_output(n):
    q = torch.zeros(n, dtype=torch.int32, device=cfg.device)
    out = flaggems_sglang.seqlens_expand_triton(q, q, 0, 0)
    assert out.shape == (0,)
    assert out.dtype == torch.int32
    assert out.device == q.device


def _checked_backend():
    if flaggems_sglang.vendor_name not in ("hygon", "ascend"):
        pytest.skip("Input validation is specific to the Hygon/Ascend Hosts")
    if reference_mode_enabled():
        pytest.skip(
            "PyTorch reference has no backend Host validation contract"
        )
    return flaggems_sglang.seqlens_expand_triton


@pytest.mark.seqlens_expand_triton
@pytest.mark.parametrize(
    "invalid,error",
    [
        ("q_int64", TypeError),
        ("kv_int64", TypeError),
        ("q_float", TypeError),
        ("kv_float", TypeError),
        ("q_2d", ValueError),
        ("kv_2d", ValueError),
        ("different_lengths", ValueError),
        ("negative_total", ValueError),
        ("negative_max_q", ValueError),
        ("float_total", TypeError),
        ("float_max_q", TypeError),
        ("cpu_input", ValueError),
    ],
)
def test_seqlens_expand_triton_invalid_input(invalid, error):
    candidate = _checked_backend()
    q = torch.tensor([1, 2], dtype=torch.int32, device=cfg.device)
    kv = torch.tensor([3, 4], dtype=torch.int32, device=cfg.device)
    total, max_q = 3, 2
    if invalid == "q_int64":
        q = q.to(torch.int64)
    elif invalid == "kv_int64":
        kv = kv.to(torch.int64)
    elif invalid == "q_float":
        q = q.to(torch.float32)
    elif invalid == "kv_float":
        kv = kv.to(torch.float32)
    elif invalid == "q_2d":
        q = q.reshape(1, 2)
    elif invalid == "kv_2d":
        kv = kv.reshape(1, 2)
    elif invalid == "different_lengths":
        kv = kv[:1]
    elif invalid == "negative_total":
        total = -1
    elif invalid == "negative_max_q":
        max_q = -1
    elif invalid == "float_total":
        total = 3.5
    elif invalid == "float_max_q":
        max_q = 2.5
    else:
        q, kv = q.cpu(), kv.cpu()
    with pytest.raises(error):
        candidate(q, kv, total, max_q)

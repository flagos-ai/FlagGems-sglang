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

"""Correctness tests for kpool_write_tail_and_maybe_compress."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)
from flaggems_sglang.runtime import torch_device_fn

from . import conftest as cfg

OP = "kpool_write_tail_and_maybe_compress"
pytestmark = pytest.mark.kpool_write_tail_and_maybe_compress


def _logical_starts(ws, kpool, n):
    max_closed = (n + kpool - 1) // kpool
    offs = torch.arange(max_closed, device=ws.device, dtype=torch.int32)
    return ((ws[:, None] // kpool) * kpool + offs * kpool).reshape(-1)


def _case(
    bs,
    kpool=4,
    n=6,
    *,
    score_dtype=torch.bfloat16,
    tail_score_dtype=None,
    tail_k_dtype=torch.bfloat16,
    round_scale=False,
    starts=None,
    effective=None,
    padded=(),
    ring_size=None,
    slots_per_page=64,
    seed=9,
):
    dev = cfg.device
    max_closed = (n + kpool - 1) // kpool
    ring = kpool + n if ring_size is None else ring_size
    gen = torch.Generator(device=dev).manual_seed(seed)
    rand = lambda sz, dt: torch.randn(sz, device=dev, generator=gen).to(dt)
    req = torch.arange(bs - 1, -1, -1, device=dev, dtype=torch.int64) + 1
    ws = torch.tensor(
        [255 * kpool + kpool - 1] * bs if starts is None else starts,
        device=dev,
        dtype=torch.int32,
    )
    stride = max(2 * slots_per_page, max_closed + 2)
    loc = (
        torch.arange(bs, device=dev, dtype=torch.int64)[:, None] * stride
        + (slots_per_page - 1)
        + torch.arange(max_closed, device=dev, dtype=torch.int64)[None, :]
    )
    pages = max(1, (int(loc.max().item()) // slots_per_page + 2) if bs else 1)
    out_loc = torch.arange(1, bs * n + 1, device=dev, dtype=torch.int64)
    for b in padded:
        out_loc[b * n], req[b] = 0, -100
    ts_dt = score_dtype if tail_score_dtype is None else tail_score_dtype
    eff = (
        None
        if effective is None
        else torch.tensor(effective, device=dev, dtype=torch.int32)
    )
    return dict(
        pool=SimpleNamespace(
            index_kpool=kpool,
            tail_extra_slots=n,
            index_head_dim=128,
            slots_per_page=slots_per_page,
        ),
        buf=torch.full(
            (pages, slots_per_page * 132), 0xA5, device=dev, dtype=torch.uint8
        ),
        key=rand((bs * n, 128), torch.bfloat16),
        score=rand((bs * n, 128), score_dtype),
        tail_k=rand((bs + 2, ring, 128), tail_k_dtype),
        tail_score=rand((bs + 2, ring, 128), ts_dt),
        ape=rand((kpool, 128), torch.float32),
        req_pool_indices=req,
        write_start=ws,
        tail_logical_start=_logical_starts(ws, kpool, n),
        write_loc=loc.reshape(-1),
        out_cache_loc=out_loc,
        num_draft_tokens=n,
        round_scale=round_scale,
        effective_n_per_batch=eff,
    )


def _strided_case(kpool, tail_score_dtype):
    inputs = _case(
        3,
        kpool,
        4 if kpool == 4 else 1,
        tail_score_dtype=tail_score_dtype,
        round_scale=True,
    )
    for name in ("key", "score", "tail_k", "tail_score", "ape"):
        val = inputs[name]
        steps = (
            (2, 2)
            if name in ("key", "score")
            else (2,) * (val.ndim - 1) + (1,)
        )
        buf = val.new_full(tuple(d * s for d, s in zip(val.shape, steps)), -7)
        inputs[name] = buf[tuple(slice(None, None, s) for s in steps)].copy_(
            val
        )
    return inputs


def _unaligned_case(bs, n, score_dtype, tail_score_dtype):
    inputs = _case(
        bs,
        4,
        n,
        score_dtype=score_dtype,
        tail_score_dtype=tail_score_dtype,
        round_scale=True,
    )
    for name, val in list(inputs.items()):
        if isinstance(val, torch.Tensor):
            shift = 4 if name == "buf" else 1
            view = val.new_zeros(val.numel() + shift)[shift:].view_as(val)
            view.copy_(val)
            inputs[name] = view
    return inputs


def _extreme_case(kind, round_scale):
    if kind == "clamped-gate":
        return _case(
            4, 4, 6, effective=[-3, 0, 2, 11], round_scale=round_scale
        )
    inputs = _case(3, 4, 6, round_scale=round_scale)
    if kind == "zero":
        inputs["key"].zero_()
        inputs["tail_k"].zero_()
    else:
        for name in ("score", "tail_score", "ape"):
            inputs[name].mul_(500.0)
    return inputs


def _copy(inputs, device):
    return {
        k: (v.to(device).clone() if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }


def _unpack_cache(buf, slots, locs):
    q = buf[:, : slots * 128].contiguous().view(torch.int8).float()
    s = buf[:, slots * 128 :].contiguous().view(torch.float32)
    return q.reshape(-1, 128)[locs], s.reshape(-1)[locs]


def _check(before, actual, expected):
    for name in ("tail_k", "tail_score"):
        torch.testing.assert_close(
            actual[name].cpu(), expected[name].cpu(), atol=0, rtol=0
        )
    buf0, got, want = (
        before["buf"].cpu(),
        actual["buf"].cpu(),
        expected["buf"].cpu(),
    )
    n = before["num_draft_tokens"]
    size, slots = before["pool"].index_kpool, before["pool"].slots_per_page
    ws = before["write_start"].cpu().tolist()
    gate = before["effective_n_per_batch"]
    gate = [
        min(max(g, 0), n)
        for g in ([n] * len(ws) if gate is None else gate.cpu().tolist())
    ]
    locs = (
        before["write_loc"]
        .reshape(len(ws), (n + size - 1) // size)
        .cpu()
        .tolist()
    )
    out = before["out_cache_loc"].cpu().tolist()
    untouched, touched = torch.ones_like(buf0, dtype=torch.bool), []
    for b, start in enumerate(ws):
        if out[b * n] == 0:
            continue
        for loc in locs[b][: (start + gate[b]) // size - start // size]:
            touched.append(loc)
            page, slot = divmod(loc, slots)
            untouched[page, slot * 128 : (slot + 1) * 128] = False
            untouched[
                page, slots * 128 + slot * 4 : slots * 128 + (slot + 1) * 4
            ] = False
    torch.testing.assert_close(got[untouched], buf0[untouched], atol=0, rtol=0)
    if touched:
        q_got, s_got = _unpack_cache(got, slots, touched)
        q_want, s_want = _unpack_cache(want, slots, touched)
        torch.testing.assert_close(s_got, s_want, atol=1e-8, rtol=1e-2)
        assert torch.all((q_got - q_want).abs() <= 1.0)
        x_got, x_want = q_got * s_got[:, None], q_want * s_want[:, None]
        if flaggems_sglang.vendor_name == "enflame":
            # fp32 squaring overflows at extreme quantization scales.
            x_got, x_want = x_got.double(), x_want.double()
        rmse = (
            x_got - x_want
        ).square().mean().sqrt() / x_want.square().mean().sqrt().clamp_min(
            1e-8
        )
        assert rmse < 0.015
    for name, val in before.items():
        if isinstance(val, torch.Tensor) and name not in (
            "buf",
            "tail_k",
            "tail_score",
        ):
            torch.testing.assert_close(
                actual[name].cpu(), val.cpu(), atol=0, rtol=0
            )


def _inplace_case(inputs):
    expected_inputs = _copy(inputs, "cpu" if cfg.TO_CPU else cfg.device)
    actual_inputs = _copy(inputs, cfg.device)

    def check(actual, expected):
        assert actual is None and expected is None
        _check(inputs, actual_inputs, expected_inputs)

    return dict(**actual_inputs, reference_inputs=expected_inputs, check=check)


def _run_case(case):
    check = case.pop("check")
    ref_inputs = case.pop("reference_inputs", case)
    reference = get_reference(OP)
    expected = reference(**ref_inputs)
    check(get_candidate(OP, reference=reference)(**case), expected)


_SCENARIO_FACTORIES = [
    # Core P=4 decode, verify, gating, padding, and multi-pool split paths.
    partial(_case, 0, 4, 6),
    partial(_case, 1, 4, 1, starts=[0]),
    partial(_case, 1, 4, 1, starts=[3], round_scale=True),
    partial(_case, 3, 4, 3, starts=[6, 15, 255], round_scale=True),
    partial(_case, 3, 4, 6, round_scale=False),
    partial(_case, 3, 4, 6, round_scale=True),
    partial(_case, 4, 4, 6, effective=[0, 1, 2, 6], round_scale=True),
    partial(_case, 3, 4, 6, padded=(0, 2), round_scale=True),
    partial(_case, 2, 4, 6, padded=(0, 1)),
    partial(_case, 17, 4, 9, round_scale=True),
    partial(_case, 8, 4, 12, round_scale=True),
    partial(_case, 65, 4, 6, slots_per_page=16, round_scale=True),
    partial(_case, 257, 4, 9, slots_per_page=16, round_scale=True),
    # Other pool sizes (P=1, 3, 8, 16, 17) and short-ring wrap-around.
    partial(_case, 3, 1, 3, round_scale=True),
    partial(_case, 4, 3, 4, round_scale=True),
    partial(_case, 3, 8, 2, starts=[0, 3, 8]),
    partial(_case, 16, 8, 6, slots_per_page=8, round_scale=True),
    partial(_case, 8, 8, 10, slots_per_page=8, round_scale=True),
    partial(_case, 8, 16, 1, slots_per_page=4, round_scale=True),
    partial(_case, 8, 16, 4, slots_per_page=4, round_scale=True),
    partial(_case, 8, 16, 8, slots_per_page=4, round_scale=True),
    partial(_case, 4, 17, 1, round_scale=True),
    partial(_case, 4, 17, 4, round_scale=False),
    partial(_case, 4, 4, 6, ring_size=4, round_scale=True),
    partial(_case, 4, 4, 1, ring_size=2, round_scale=True),
    partial(_case, 4, 8, 6, ring_size=8, round_scale=True),
    partial(_case, 4, 4, 6, slots_per_page=1, round_scale=True),
    # Score/tail dtypes, write visibility, strided views, and alignment.
    partial(_case, 4, 4, 6, score_dtype=torch.float16, round_scale=True),
    partial(_case, 4, 4, 6, score_dtype=torch.float32, round_scale=False),
    partial(_case, 4, 4, 1, tail_k_dtype=torch.float16, round_scale=True),
    partial(_case, 4, 16, 1, tail_score_dtype=torch.float32, round_scale=True),
    partial(_strided_case, 4, torch.bfloat16),
    partial(_strided_case, 16, torch.float32),
    partial(_strided_case, 17, torch.float16),
    partial(_unaligned_case, 8, 6, torch.bfloat16, torch.bfloat16),
    partial(_unaligned_case, 8, 6, torch.float16, torch.float32),
    # Quantization and clamping extremes.
    partial(_extreme_case, "zero", False),
    partial(_extreme_case, "zero", True),
    partial(_extreme_case, "large-score", False),
    partial(_extreme_case, "large-score", True),
    partial(_extreme_case, "clamped-gate", True),
]
if cfg.QUICK_MODE:
    _SCENARIO_FACTORIES = [_SCENARIO_FACTORIES[i] for i in (4, 6, 7, 18)]

_CASE_FACTORIES = [
    lambda fn=fn: _inplace_case(fn()) for fn in _SCENARIO_FACTORIES
]
CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


@pytest.mark.parametrize("case_idx", CORRECTNESS_CASES)
def test_kpool_write_tail_and_maybe_compress(case_idx):
    _run_case(_CASE_FACTORIES[case_idx]())


@pytest.mark.parametrize("bs,kpool,n", [(8, 4, 6), (16, 8, 6)])
@pytest.mark.parametrize("basis_index", [1, 2, 4, 8, 16, 32, 64])
def test_hadamard_basis(bs, kpool, n, basis_index):
    """Exercise all seven butterfly stages of the 128-point WHT."""
    inputs = _case(bs, kpool, n, round_scale=True)
    inputs["key"].zero_()
    inputs["tail_k"].zero_()
    inputs["key"][:, basis_index] = 1.0
    inputs["tail_k"][:, :, basis_index] = 1.0
    _run_case(_inplace_case(inputs))


@pytest.mark.parametrize("magnitude", [0.0, 1e-8, 1e-4, 1.0, 1e4, 1e20, 1e35])
def test_round_scale_power_of_two_extremes(magnitude):
    """Rounded power-of-two scales stay finite across dynamic-range extremes."""
    inputs = _case(4, 4, 6, round_scale=True)
    inputs["key"].fill_(magnitude)
    inputs["tail_k"].fill_(magnitude)
    for name in ("score", "tail_score", "ape"):
        inputs[name].zero_()
    _run_case(_inplace_case(inputs))


@pytest.mark.parametrize("kpool,n", [(4, 6), (16, 1)])
def test_graph_replay(kpool, n):
    """CUDA Graph capture and replay must consume updated tensors and plans."""
    inputs = _case(8, kpool, n, effective=[0, 1, 2, n] * 2, round_scale=True)
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    if reference_mode_enabled():
        _run_case(_inplace_case(inputs))
        return
    device = inputs["buf"].device
    graph_type = getattr(
        torch_device_fn,
        "NPUGraph" if device.type == "npu" else "CUDAGraph",
        None,
    )
    if graph_type is None:
        pytest.skip("Device does not expose graph replay")
    current = torch_device_fn.current_stream(device)
    stream = torch_device_fn.Stream(device=device)
    stream.wait_stream(current)
    graph = graph_type()
    with torch_device_fn.stream(stream):
        candidate(**inputs)
        with torch_device_fn.graph(graph, stream=stream):
            candidate(**inputs)
    current.wait_stream(stream)
    for step in range(2):
        inputs["key"].neg_()
        inputs["score"].mul_(0.5)
        inputs["write_start"].add_(1 + step)
        inputs["tail_logical_start"].copy_(
            _logical_starts(inputs["write_start"], kpool, n)
        )
        inputs["req_pool_indices"].copy_(inputs["req_pool_indices"].roll(1))
        inputs["buf"].fill_(0xA5)
        before = _copy(inputs, device)
        expected = _copy(inputs, "cpu" if cfg.TO_CPU else device)
        assert reference(**expected) is None
        graph.replay()
        current.synchronize()
        _check(before, inputs, expected)

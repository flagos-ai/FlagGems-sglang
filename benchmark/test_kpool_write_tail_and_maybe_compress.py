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

"""GLM-5.3 INT8 ring-write and pool-compression latency benchmark."""

import random
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.kpool_write_tail_and_maybe_compress import (
    kpool_write_tail_and_maybe_compress as original,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

REQUEST_CAPACITY = 1024
CACHE_PAGES = 16385  # 16384 data pages + page 0 reserved for padding.
PAGE_COLUMNS = 16
_SPEC_MODES = ("target_verify", "draft_extend_v2")


class Case(NamedTuple):
    mode: str
    batch: int
    draft: int = 0
    phase: int = -1
    advance: str = "mixed"
    active: int = -1
    boundary: bool = False
    pool_size: int = 4


def _build_cases():
    """Build the unified 28-case GLM-5.3 benchmark suite."""
    cases = [
        # Small-batch anchors (4: decode B=1/32 + verify/extend B=32, N=4).
        Case("decode", 1, phase=3),
        Case("decode", 32),
        *(Case(m, 32, 4) for m in _SPEC_MODES),
        # Small-batch multi-pool, page boundary, padding, and acceptance (6).
        *(Case(m, 32, 9) for m in _SPEC_MODES),
        *(Case(m, 32, 9, phase=3, boundary=True) for m in _SPEC_MODES),
        Case("draft_extend_v2", 32, 6, active=28),
        Case("draft_extend_v2", 32, 6, phase=3, advance="full"),
        # High-concurrency decode across P=4, 8, 16 (5).
        *(Case("decode", b, pool_size=p) for p in (4, 8) for b in (512, 1024)),
        Case("decode", 512, pool_size=16),
        # High-concurrency multi-pool speculative across P=4, 16 (13).
        *(Case(m, 128, d) for d in (9, 12) for m in _SPEC_MODES),
        *(Case(m, 256, d) for d in (6, 8, 9, 12) for m in _SPEC_MODES),
        Case("target_verify", 256, 8, pool_size=16),
    ]
    return [tuple(c) for c in cases]


SHAPES = _build_cases()


def _meta(case):
    p_size = case.pool_size
    n = 1 if case.mode == "decode" else case.draft
    return p_size, n, 64 // p_size


def _descriptors(case):
    """Build deterministic per-request page tables and pool write plans."""
    p_size, n, slots = _meta(case)
    active_cnt = case.batch if case.active < 0 else case.active
    max_closed = (n + p_size - 1) // p_size
    pages = random.Random(103).sample(
        range(1, CACHE_PAGES), case.batch * PAGE_COLUMNS
    )
    reqs = random.Random(23).sample(range(1, REQUEST_CAPACITY + 1), case.batch)
    pad_start = {"decode": 0, "target_verify": 1, "draft_extend_v2": p_size}[
        case.mode
    ]
    starts, bases, locs, out, eff = [], [], [], [], []
    for b in range(case.batch):
        live = b < active_cnt
        if case.phase >= 0:
            phase = case.phase
        else:
            phase = (0, 3, 1, 2)[b % 4] if p_size == 4 else (b * 3) % p_size
        base_pos = (
            (512 - p_size) if case.boundary else 256 + (b * 7 % 16) * p_size
        )
        start = base_pos + phase
        row = pages[b * PAGE_COLUMNS : (b + 1) * PAGE_COLUMNS]
        mixed = (1, min(2, n), max(1, n // 2), n)[(b + b // p_size) % 4]
        adv = {"one": 1, "full": n, "mixed": min(n, mixed)}[case.advance]
        if not live:
            reqs[b], row, start, adv = 0, [0] * PAGE_COLUMNS, pad_start, n
        starts.append(start)
        eff.append(adv)
        pool0 = start // p_size
        for off in range(max_closed):
            pid = pool0 + off
            bases.append(pid * p_size)
            locs.append(row[pid // slots] * slots + pid % slots)
        for tok in range(n):
            pos = start + tok
            out.append(row[pos // 64] * 64 + pos % 64 if live else 0)
    return reqs, starts, bases, locs, out, eff


def _input_fn(shape, cur_dtype, device):
    case = Case(*shape)
    p_size, n, slots = _meta(case)
    reqs, starts, bases, locs, out, eff = _descriptors(case)
    gen = torch.Generator(device=device).manual_seed(9)
    rand = lambda sz, dt=cur_dtype: torch.randn(
        sz, device=device, generator=gen
    ).to(dt)
    ten = lambda vals, dt: torch.tensor(vals, dtype=dt, device=device)
    tail_shape = (REQUEST_CAPACITY + 1, p_size + case.draft, 128)
    gated = case.mode == "draft_extend_v2"
    yield (
        dict(
            pool=SimpleNamespace(
                index_kpool=p_size,
                tail_extra_slots=case.draft,
                index_head_dim=128,
                slots_per_page=slots,
            ),
            buf=torch.full(
                (CACHE_PAGES, slots * 132),
                0xA5,
                device=device,
                dtype=torch.uint8,
            ),
            key=rand((case.batch * n, 128), torch.bfloat16),
            score=rand((case.batch * n, 128)),
            tail_k=rand(tail_shape, torch.bfloat16),
            tail_score=rand(tail_shape),
            ape=rand((p_size, 128), torch.float32),
            req_pool_indices=ten(reqs, torch.int64),
            write_start=ten(starts, torch.int32),
            tail_logical_start=ten(bases, torch.int32),
            write_loc=ten(locs, torch.int64),
            out_cache_loc=ten(out, torch.int64),
            num_draft_tokens=n,
            round_scale=True,
            effective_n_per_batch=ten(eff, torch.int32) if gated else None,
        ),
    )


def _case_fn(shape, cur_dtype):
    case = Case(*shape)
    p_size, n, slots = _meta(case)
    gated = case.mode == "draft_extend_v2"
    max_closed = (n + p_size - 1) // p_size
    tail_shape = (REQUEST_CAPACITY + 1, p_size + case.draft, 128)
    yield BenchmarkCasePlan(
        shape={
            "buf": (CACHE_PAGES, slots * 132),
            "key": (case.batch * n, 128),
            "score": (case.batch * n, 128),
            "tail_k": tail_shape,
            "tail_score": tail_shape,
            "ape": (p_size, 128),
            "req_pool_indices": (case.batch,),
            "write_start": (case.batch,),
            "tail_logical_start": (case.batch * max_closed,),
            "write_loc": (case.batch * max_closed,),
            "out_cache_loc": (case.batch * n,),
            "effective_n_per_batch": (case.batch,) if gated else None,
        },
        params={
            "configuration": shape,
            "scenario": case.mode,
            "bs": case.batch,
            "active_batch": case.batch if case.active < 0 else case.active,
            "index_kpool": p_size,
            "tail_extra_slots": case.draft,
            "num_draft_tokens": n,
            "slots_per_page": slots,
            "phase": "mixed" if case.phase < 0 else case.phase,
            "page_boundary": case.boundary,
            "effective_n": case.advance if gated else None,
            "round_scale": True,
            "score_dtype": str(cur_dtype),
        },
        builder_args=(shape,),
    )


@pytest.mark.kpool_write_tail_and_maybe_compress
def test_perf_kpool_write_tail_and_maybe_compress():
    if flaggems_sglang.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU triton backend rejects tt.gather in the shared "
            "baseline kernel, so the baseline leg cannot be timed"
        )
    bench = OpBenchmark(
        op_name="kpool_write_tail_and_maybe_compress",
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        shape_desc="(mode, bs, draft, phase, advance, active, boundary, pool_size)",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

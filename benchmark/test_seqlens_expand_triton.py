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

"""Benchmark sequence-length expansion against the original Triton op."""

from typing import NamedTuple

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.seqlens_expand_triton import (
    seqlens_expand_triton as original,
)
from flaggems_sglang.utils.rng_utils import create_generator

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark


class Case(NamedTuple):
    n: int
    max_q: int = 8


SHAPES = [Case(n) for n in (1, 8, 64, 512, 4096)]
MORE_SHAPES = [
    Case(8, 8192),
    Case(64, 1024),
    Case(64, 128),
    Case(512, 64),
    Case(8192, 8),
    Case(3072, 8),
    Case(769, 8),
]


def _case_fn(shape, cur_dtype):
    case = Case(*shape)
    yield BenchmarkCasePlan(
        shape={"extend_seq_lens": (case.n,), "seq_lens": (case.n,)},
        params={
            "configuration": shape,
            "seed": 0,
            "n": case.n,
            "max_q": case.max_q,
        },
        builder_args=(shape,),
    )


def _input_fn(shape, cur_dtype, device):
    case = Case(*shape)
    rng = create_generator(device, seed=0)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device sampling rejects a CPU generator; draw on CPU then move.
        q = torch.randint(
            1,
            case.max_q + 1,
            (case.n,),
            dtype=torch.int32,
            device=rng.device,
            generator=rng,
        ).to(device)
        kv = torch.randint(
            1,
            8192,
            (case.n,),
            dtype=torch.int32,
            device=rng.device,
            generator=rng,
        ).to(device)
    else:
        q = torch.randint(
            1,
            case.max_q + 1,
            (case.n,),
            dtype=torch.int32,
            device=device,
            generator=rng,
        )
        kv = torch.randint(
            1, 8192, (case.n,), dtype=torch.int32, device=device, generator=rng
        )
    yield q, kv, int(q.sum().item()), int(q.max().item())


@pytest.mark.seqlens_expand_triton
def test_perf_seqlens_expand_triton():
    bench = OpBenchmark(
        op_name="seqlens_expand_triton",
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="n, max_q",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

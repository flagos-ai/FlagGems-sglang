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

"""Benchmark round-robin query splitting across context-parallel ranks."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.nsa_cp_round_robin_split_q_seqs import (
    nsa_cp_round_robin_split_q_seqs as original,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

OP_NAME = "nsa_cp_round_robin_split_q_seqs"


def _rank_cases(label, cp_size, ranks, pattern, repetitions=1):
    return tuple(
        (f"{label}_r{rank}", cp_size, rank, pattern, repetitions)
        for rank in ranks
    )


_BASE_CASES = (
    *_rank_cases("deepseek_1k", 8, (0,), (1024,)),
    *_rank_cases("deepseek_8k", 8, (7,), (8192,)),
    *_rank_cases("deepseek_16k", 8, (0,), (16384,)),
    *_rank_cases("sglang_mixed", 4, range(4), (1534, 161, 353)),
    *_rank_cases("glm_mixed", 4, range(4), (384, 512, 512, 640)),
    *_rank_cases("glm_uniform", 4, (0, 3), (1024,), repetitions=4),
    *_rank_cases(
        "chunk_b8",
        8,
        (0, 7),
        (1023, 1025, 2047, 4097),
        repetitions=2,
    ),
    *_rank_cases(
        "chunk_b24",
        8,
        (0, 7),
        (1534, 161, 353),
        repetitions=8,
    ),
    *_rank_cases(
        "chunk_b64",
        8,
        (0, 7),
        (127, 129, 255, 513),
        repetitions=16,
    ),
    *_rank_cases("chunk_tail", 8, (7,), (16383,)),
    *_rank_cases(
        "chunk_b128",
        8,
        (0, 7),
        (63, 65, 127, 257),
        repetitions=32,
    ),
    *_rank_cases(
        "short_b64",
        8,
        (0, 7),
        tuple(range(1, 9)),
        repetitions=8,
    ),
    *_rank_cases("smoke_unsplit", 1, (0,), (3, 2, 5)),
    *_rank_cases("smoke_uneven", 2, (0, 1), (3, 1, 4, 2)),
    *_rank_cases("smoke_filter_empty", 4, (3,), (1, 0, 7, 3, 2)),
    *_rank_cases("smoke_empty_output", 4, (3,), (1,)),
)


# Probe the 64- and 128-request tile boundaries within a 16K token budget.
_CHUNK_PATTERN = (63, 65, 127, 257) * 32
CORE_CASES = _BASE_CASES + tuple(
    case
    for n in (63, 65, 80, 96, 127)
    for cp in (4, 8)
    for case in _rank_cases(
        f"mixed_b{n}_cp{cp}",
        cp,
        (0, cp - 1),
        _CHUNK_PATTERN[:n],
    )
)

# Extend short_b64 to cover partial waves and filtering across tile boundaries.
MORE_CASES = tuple(
    case
    for n in (31, 32, 33, 48, 62, 65, 96, 127, 128, 129)
    for case in _rank_cases(
        f"short_b{n}",
        8,
        (0, 7),
        tuple(i % 8 + 1 for i in range(n)),
    )
)


def _input_fn(case, dtype, device):
    _, _, cp_size, rank, pattern, repetitions = case
    lengths = list(pattern) * repetitions
    yield (
        lengths,
        torch.tensor(lengths, dtype=dtype, device=device),
        cp_size,
        rank,
    )


def _case_fn(case, dtype):
    suite, name, cp_size, rank, pattern, repetitions = case
    lengths = list(pattern) * repetitions
    yield BenchmarkCasePlan(
        shape={"extend_seqs": (len(lengths),)},
        params={
            "suite": suite,
            "name": name,
            "batch_size": len(lengths),
            "cp_size": cp_size,
            "rank": rank,
            "length_pattern": list(pattern),
            "pattern_repetitions": repetitions,
            "extend_seq_lens": lengths,
            "total_extend_tokens": sum(lengths),
        },
        builder_args=(case,),
    )


@pytest.mark.nsa_cp_round_robin_split_q_seqs
def test_perf_nsa_cp_round_robin_split_q_seqs():
    bench = OpBenchmark(
        op_name=OP_NAME,
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=[("core", *case) for case in CORE_CASES],
        more_shapes=[("comprehensive", *case) for case in MORE_CASES],
        shape_desc="batch_size, cp_size, rank, extend_seq_lens",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

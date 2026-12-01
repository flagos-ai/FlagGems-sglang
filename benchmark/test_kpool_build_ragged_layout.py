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

"""Ragged K-pool benchmarks using the repository case and timing APIs."""
from functools import partial

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.kpool_build_ragged_layout import (
    kpool_build_ragged_layout as triton_baseline,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

# (case code, pages per row, queries per row, slots, unaligned, table padding)
# K01-K04: GLM EXTEND trace shapes; K12-K17: designed large-shape coverage.
SHAPES = [
    ("K01", (1024,), (6144,), 16, True, 0),
    ("K02", (992,), (8192,), 16, True, 0),
    ("K03", (976, 976), (4096, 4096), 16, True, 0),
    ("K04", (992, 992), (4096, 4096), 16, True, 0),
    ("K12", (4096,), (32768,), 16, True, 0),
    ("K13", (16384,), (131072,), 16, False, 0),
    ("K14", (2048,) * 4, (8192,) * 4, 16, True, 0),
    ("K15", (1024,) * 16, (4096,) * 16, 16, False, 0),
    (
        "K16",
        (512, 1024, 1536, 2048, 2560, 3072, 3584, 4096),
        (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384),
        64,
        True,
        0,
    ),
    ("K17", (1025,) * 33, (4097,) * 33, 16, True, 7),
]


def _input_fn(shape, cur_dtype, device):
    _, pages, queries, slots, unaligned, padding = shape
    rows = len(pages)
    width = max((1, *pages)) + padding
    table = torch.arange(rows * width, dtype=cur_dtype).reshape(rows, width)
    page_starts = [sum(pages[:i]) for i in range(rows)]
    query_starts = [sum(queries[:i]) for i in range(rows)]
    lengths = [
        max(0, pages[i] * slots - j)
        for i in range(rows)
        for j in range(queries[i])
    ]

    def planner(values):
        values = list(values)
        if unaligned:
            return torch.tensor(
                [-9] + values, dtype=torch.int32, device=device
            )[1:]
        return torch.tensor(values, dtype=torch.int32, device=device)

    yield (
        table.to(device),
        planner(page_starts),
        planner(pages),
        planner(query_starts),
        planner(queries),
        planner(lengths),
        slots,
        sum(pages),
        sum(queries),
    )


def _case_fn(shape, cur_dtype, version):
    code, pages, queries, slots, unaligned, padding = shape
    rows = len(pages)
    width = max((1, *pages)) + padding
    yield BenchmarkCasePlan(
        shape={
            "full_page_table": (rows, width),
            "cu_pages_excl": (rows,),
            "ragged_pool_pages": (rows,),
            "cu_q_len_excl": (rows,),
            "ragged_q_len": (rows,),
            "pooled_seq_lens_expanded": (sum(queries),),
        },
        params={
            "configuration": shape,
            "case_code": code,
            "version": version,
            "pages_per_row": pages,
            "queries_per_row": queries,
            "slots_per_page": slots,
            "total_pool_pages": sum(pages),
            "total_q": sum(queries),
            "unaligned": unaligned,
            "table_padding": padding,
        },
        builder_args=(shape,),
    )


@pytest.mark.kpool_build_ragged_layout
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_perf_kpool_build_ragged_layout(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    bench = OpBenchmark(
        op_name="kpool_build_ragged_layout",
        # Keep the initial Triton implementation as the performance baseline.
        torch_op=triton_baseline,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=SHAPES,
        shape_desc="case, pages, queries, slots, unaligned, padding",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

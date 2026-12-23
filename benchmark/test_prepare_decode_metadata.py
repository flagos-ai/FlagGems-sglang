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

from functools import partial

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.prepare_decode_metadata import (
    prepare_decode_metadata as triton_baseline,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

PARAMETERS = (
    "B",
    "width",
    "kpool",
    "page_size",
    "topk",
    "dtype",
    "real",
    "mode",
    "padding",
    "real_extra",
    "lengths",
)
# Pruned large/representative cases selected from Hygon/Ascend benchmarks.
# Redundant/small P01, P05, P06, P09, P12 and boundary C01-C32 run in tests/test_prepare_decode_metadata.py.
SHAPES = [
    ("P02", 8, 131072, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("P03", 64, 32768, 1, 64, 2048, "int64", False, "full", 0, 0, None),
    ("P04", 64, 32768, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("P07", 128, 131072, 1, 64, 2048, "int64", False, "full", 0, 0, None),
    ("P08", 128, 131072, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("P10", 256, 4096, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("P11", 256, 131072, 4, 64, 2048, "int64", True, "full", 0, 0, None),
]


def _input_fn(shape, cur_dtype, device):
    params = dict(zip(PARAMETERS, shape[1:]))
    if params["lengths"] is None:
        params.pop("lengths")
    batch_size = params["B"]
    table_width = params["width"]
    row_padding = params.get("padding", 0)
    index_dtype = getattr(torch, params["dtype"])
    device = device
    # Nonidentity request rows and repeated requests exercise indirection.
    request_pool_size = max(batch_size + 2, 3)
    table = (
        (
            torch.arange(
                request_pool_size * (table_width + row_padding),
                dtype=torch.int64,
            ).reshape(request_pool_size, table_width + row_padding)
            * 104729
        )
        % 10000019
    ).int()
    indices = (
        torch.arange(batch_size, dtype=index_dtype) * 7 + 1
    ) % request_pool_size
    lengths = params.get(
        "lengths",
        [
            (
                table_width
                if params.get("mode") == "full"
                else [0, 1, table_width][row_index % 3]
            )
            for row_index in range(batch_size)
        ],
    )

    def out(shape):
        return torch.full(shape, -99, dtype=torch.int32, device=device)

    args = [
        table.to(device)[:, :table_width],
        indices.to(device),
        torch.tensor(lengths, dtype=index_dtype, device=device),
    ]
    real_width = (table_width + params["page_size"] - 1) // params[
        "page_size"
    ] + params.get("real_extra", 0)
    output_kwargs = dict(
        cache_lens=out((batch_size,)),
        cu_lens=out((batch_size + 1,)),
        nsa_lens=out((batch_size,)),
        nsa_cu_lens=out((batch_size + 1,)),
        expanded_lens=out((batch_size,)),
        page_table=out((batch_size, table_width + row_padding))[
            :, :table_width
        ],
        real_page_table=(
            out((batch_size, real_width + row_padding))[:, :real_width]
            if params["real"]
            else None
        ),
        nsa_topk=params["topk"],
        kpool=params["kpool"],
        page_size=params["page_size"],
    )
    yield (*args, output_kwargs)


def _case_fn(shape, cur_dtype, version):
    params = dict(zip(PARAMETERS, shape[1:]))
    batch_size, table_width = params["B"], params["width"]
    real_width = (table_width + params["page_size"] - 1) // params[
        "page_size"
    ] + params["real_extra"]
    yield BenchmarkCasePlan(
        shape={
            "req_to_token": (max(batch_size + 2, 3), table_width),
            "req_indices": (batch_size,),
            "seq_lens": (batch_size,),
            "page_table": (batch_size, table_width),
            "real_page_table": (
                (batch_size, real_width) if params["real"] else None
            ),
        },
        params={
            "configuration": shape,
            "case_code": shape[0],
            "version": version,
            **params,
        },
        builder_args=(shape,),
    )


@pytest.mark.prepare_decode_metadata
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_perf_prepare_decode_metadata(version, monkeypatch):
    if flaggems_sglang.vendor_name == "enflame":
        pytest.skip(
            "shared Triton baseline rejects GCU metadata tensors, "
            "so the baseline leg cannot be timed on this backend"
        )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    bench = OpBenchmark(
        op_name="prepare_decode_metadata",
        # Keep the initial Triton implementation as the performance baseline.
        torch_op=triton_baseline,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=SHAPES,
        shape_desc="(case, B, width, kpool, page_size, topk, index_dtype, real, mode, padding, real_extra, lengths)",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

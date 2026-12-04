# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Measure three versions against the frozen SGLang Golden."""
from functools import partial

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.get_last_loc_triton_safe import (
    get_last_loc_triton_safe as triton_baseline,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

# (case, batch, rows, columns, prefix dtype, request dtype, padding, pattern)
# L01-L12: SGLang community performance workloads.
SHAPES = [
    ("L01", 1, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L02", 2, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L03", 4, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L04", 8, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L05", 16, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L06", 32, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L07", 64, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L08", 128, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L09", 256, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L10", 512, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L11", 1024, 2048, 16384, "int64", "int64", 0, "mixed"),
    ("L12", 20, 4097, 6148, "int64", "int64", 0, "mixed"),
]


def _input_fn(shape, dtype, device):
    (
        _,
        batch_size,
        num_rows,
        num_columns,
        prefix_dtype,
        index_dtype,
        padding,
        pattern,
    ) = shape
    generator = torch.Generator().manual_seed(812)
    table = torch.randint(
        0,
        2147483647,
        (num_rows, num_columns + padding),
        generator=generator,
        dtype=torch.int32,
    )
    # Deliberate values beyond FP32's exact integer range and both sign limits.
    table[:, 0] = -2147483648
    table[:, num_columns - 1] = 2147483647
    request_indices = (
        torch.arange(batch_size, dtype=getattr(torch, index_dtype)) * 17 + 3
    ) % num_rows
    prefix_lengths = (
        torch.arange(batch_size, dtype=getattr(torch, prefix_dtype)) * 127
    ) % num_columns + 1
    prefix_lengths[::7] = 0
    prefix_lengths[1::7] = 1
    prefix_lengths[2::7] = num_columns
    prefix_lengths[3::7] = -3
    # The frozen Ascend Golden may touch an inactive negative offset before
    # applying its mask. Keep those addresses inside an aligned allocation.
    # All versions receive the same logical tensor and the same storage view.
    guard = 32
    storage = torch.empty(
        table.numel() + 2 * guard, dtype=torch.int32, device=device
    )
    device_table = storage[guard:-guard].view(table.shape)
    device_table.copy_(table)
    inputs = (
        device_table[:, :num_columns],
        request_indices.to(device),
        prefix_lengths.to(device),
    )
    yield inputs


def _case_fn(shape, dtype, version):
    (
        case_code,
        batch_size,
        num_rows,
        num_columns,
        prefix_dtype,
        index_dtype,
        padding,
        pattern,
    ) = shape
    source = (
        "community-benchmark" if case_code <= "L11" else "community-test-shape"
    )
    yield BenchmarkCasePlan(
        shape={
            "req_to_token": (num_rows, num_columns),
            "req_pool_indices_tensor": (batch_size,),
            "prefix_lens_tensor": (batch_size,),
        },
        params={
            "configuration": shape,
            "case_code": case_code,
            "version": version,
            "index_dtype": index_dtype,
            "prefix_dtype": prefix_dtype,
            "row_stride": num_columns + padding,
            "pattern": pattern,
            "source": source,
            "seed": 812,
        },
        builder_args=(shape,),
    )


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_perf_get_last_loc_triton_safe(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    bench = OpBenchmark(
        op_name="get_last_loc_triton_safe",
        torch_op=triton_baseline,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=SHAPES,
        shape_desc="case, B, R, C, prefix dtype, request dtype, padding, pattern",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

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
from statistics import median
from time import perf_counter_ns

import pytest
import torch
import triton.testing

import flaggems_sglang
from baseline.gather_index_k_scale_prefix_into import (
    BENCHMARK_SHAPES,
    call_golden,
    make_inputs,
)
from flaggems_sglang.ops.gather_index_k_scale_prefix_into import (
    gather_index_k_scale_prefix_into as golden_impl,
)

from . import conftest
from .attri_util import BenchMode
from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

OP_NAME = "gather_index_k_scale_prefix_into"


class GatherBenchmark(OpBenchmark):
    def get_latency(self, op, *args, **kwargs):
        if kwargs["seq_len"] == 0:
            # There is no device event for the empty prefix.
            samples = []
            for _ in range(5):
                start = perf_counter_ns()
                for _ in range(500):
                    op(**kwargs)
                samples.append((perf_counter_ns() - start) / (500 * 1e6))
            return median(samples)
        config = conftest.Config
        if (
            flaggems_sglang.vendor_name == "ascend"
            and config.mode == BenchMode.KERNEL
        ):
            from triton.backends.ascend.testing import do_bench_npu

            # Independent samples stabilize sub-microsecond prefix copies.
            # The same profiler protocol is used for Golden and each version.
            return median(
                do_bench_npu(
                    partial(op, *args, **kwargs), warmup=10, active=100
                )
                for _ in range(3)
            )
        if (
            flaggems_sglang.vendor_name == "hygon"
            and config.mode == BenchMode.KERNEL
        ):
            return triton.testing.do_bench_cudagraph(
                partial(op, *args, **kwargs),
                rep=config.repetition,
                return_mode="median",
            )
        return super().get_latency(op, *args, **kwargs)


def _input_fn(shape, cur_dtype, device):
    (pool, buf, page_indices, seq_len, k_out, scale_out), _ = make_inputs(
        shape, device
    )
    yield (
        {
            "pool": pool,
            "buf": buf,
            "page_indices": page_indices,
            "seq_len": seq_len,
            "k_out": k_out,
            "scale_out": scale_out,
        },
    )


def _case_fn(shape, cur_dtype, version):
    (
        case_code,
        seq_len,
        slots_per_page,
        pool_pages,
        output_tail,
        dtype,
        layout,
    ) = shape
    yield BenchmarkCasePlan(
        shape={
            "buf": (pool_pages, slots_per_page * 132),
            "page_indices": (
                (seq_len + slots_per_page - 1) // slots_per_page,
            ),
            "k_out": (seq_len + output_tail, 128),
            "scale_out": (seq_len + output_tail,),
        },
        params={
            "case_code": case_code,
            "version": version,
            "seq_len": seq_len,
            "slots_per_page": slots_per_page,
            "index_dtype": dtype,
            "layout": layout,
        },
        builder_args=(shape,),
    )


def _call_prefix_impl(
    impl, pool, buf, page_indices, seq_len, k_out, scale_out
):
    # GCU caps grid.x at 65535; split long prefixes on page boundaries.
    if flaggems_sglang.vendor_name == "enflame" and seq_len > 65535:
        slots_per_page = pool.slots_per_page
        chunk = (65535 // slots_per_page) * slots_per_page
        for start in range(0, seq_len, chunk):
            end = min(start + chunk, seq_len)
            impl(
                pool,
                buf,
                page_indices[start // slots_per_page :],
                end - start,
                k_out[start:end],
                scale_out[start:end],
            )
        return None
    return call_golden(
        impl, pool, buf, page_indices, seq_len, k_out, scale_out
    )


@pytest.mark.gather_index_k_scale_prefix_into
@pytest.mark.parametrize("version", ("golden", "v0", "v1", "v2"))
def test_perf_gather_index_k_scale_prefix_into(version, monkeypatch):
    monkeypatch.setenv(
        "GET_FLAGGEMS_VERSION", "v0" if version == "golden" else version
    )
    golden = partial(_call_prefix_impl, golden_impl)
    bench = GatherBenchmark(
        op_name=OP_NAME,
        torch_op=golden,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.uint8],
        shapes=BENCHMARK_SHAPES,
        shape_desc="case, seq_len, slots, pool_pages, tail, index_dtype, layout",
    )
    if version == "golden":
        bench.set_gems(golden)
    else:
        bench.set_gems_from_module(flaggems_sglang)
    bench.run()

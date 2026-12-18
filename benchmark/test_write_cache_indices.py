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


"""Request-token cache index assignment."""


import importlib
from functools import partial
from statistics import median
from time import perf_counter_ns

import pytest
import torch

import flaggems_sglang
from baseline.write_cache_indices import BENCHMARK_SHAPES, make_inputs
from flaggems_sglang.ops.write_cache_indices import (
    write_cache_indices as golden,
)

from . import conftest
from .attri_util import BenchMode
from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark


class WriteCacheBenchmark(OpBenchmark):
    def record_shapes(self, *args, **kwargs):
        return {
            "batch": args[1].numel(),
            "prefix_tokens": sum(tensor.numel() for tensor in args[9]),
            "extend_tokens": args[0].numel(),
            "table": tuple(kwargs["req_to_token_pool"].req_to_token.shape),
        }

    def get_latency(self, op, *args, **kwargs):
        if args[1].numel() == 0:
            # An empty batch launches no device work.
            samples = []
            for _ in range(5):
                start = perf_counter_ns()
                for _ in range(500):
                    op(*args, **kwargs)
                samples.append((perf_counter_ns() - start) / (500 * 1e6))
            return median(samples)
        config = conftest.Config
        if config.mode == BenchMode.OPERATOR:
            # Repeat the repository's end-to-end timer to reduce host jitter.
            timer = super().get_latency
            return median(timer(op, *args, **kwargs) for _ in range(5))
        if config.mode != BenchMode.KERNEL:
            return super().get_latency(op, *args, **kwargs)
        # The public API creates a host pointer list and performs H2D transfer.
        # Prepare it before kernel timing; --mode operator measures the full API.
        pool = kwargs["req_to_token_pool"]
        pointers = torch.tensor(
            [tensor.data_ptr() for tensor in args[9]],
            dtype=torch.uint64,
            device=pool.device,
        )
        kernel_args = (
            pool.req_to_token,
            args[1],
            pointers,
            args[3],
            args[5],
            args[7],
            args[0],
            pool.req_to_token.shape[1],
        )
        launch = importlib.import_module(op.__module__)._launch_prepared
        call = partial(launch, kernel_args, args[4], args[6], args[8])
        if flaggems_sglang.vendor_name == "ascend":
            from triton.backends.ascend.testing import do_bench_npu

            return median(
                do_bench_npu(call, warmup=10, active=50) for _ in range(3)
            )
        # Fix graph length so Python launch cost cannot change replay size.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(128):
                    call()
            for _ in range(5):
                graph.replay()
            samples = []
            for _ in range(5):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / (128 * 20))
        torch.cuda.current_stream().wait_stream(stream)
        return median(samples)


def _input_fn(shape, cur_dtype, device):
    args, _ = make_inputs(shape, device)
    yield (*args[:-1], {"req_to_token_pool": args[-1]})


def _case_fn(shape, cur_dtype, version):
    code, prefixes, extensions, dtype, padding = shape
    yield BenchmarkCasePlan(
        shape={
            "batch": len(prefixes),
            "prefix": prefixes,
            "extend": extensions,
        },
        params={
            "case_code": code,
            "version": version,
            "dtype": dtype,
            "padding": padding,
        },
        builder_args=(shape,),
    )


@pytest.mark.write_cache_indices
@pytest.mark.parametrize("version", ("golden", "v0", "v1", "v2"))
def test_perf_write_cache_indices(version, monkeypatch):
    monkeypatch.setenv(
        "GET_FLAGGEMS_VERSION", "v0" if version == "golden" else version
    )
    bench = WriteCacheBenchmark(
        op_name="write_cache_indices",
        torch_op=golden,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int64],
        shapes=BENCHMARK_SHAPES,
        shape_desc="case, prefix lengths, extend lengths, table dtype, padding",
    )
    if version == "golden":
        bench.set_gems(golden)
    else:
        bench.set_gems_from_module(flaggems_sglang)
    bench.run()

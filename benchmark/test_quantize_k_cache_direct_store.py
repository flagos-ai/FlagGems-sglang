# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from time import perf_counter_ns

import pytest
import torch

import flaggems_sglang
from baseline.quantize_k_cache_direct_store import (
    BENCHMARK_CASES,
    build_inputs,
    storage_rows,
)
from flaggems_sglang.ops.quantize_k_cache_direct_store import (
    quantize_k_cache_direct_store as triton_baseline,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

OP_NAME = "quantize_k_cache_direct_store"


class _DirectStoreBenchmark(OpBenchmark):
    def get_latency(self, op, *args, **kwargs):
        if args[1].numel():
            return super().get_latency(op, *args, **kwargs)
        # The empty input runs the Python guard without launching a kernel.
        repetitions = 1024
        start = perf_counter_ns()
        for _ in range(repetitions):
            op(*args, **kwargs)
        return (perf_counter_ns() - start) / (repetitions * 1e6)


def _input_fn(case, cur_dtype, device):
    cache, loc, k_nope, k_rope, _ = build_inputs(case, device)
    yield cache, loc, k_nope, k_rope


def _case_fn(case, cur_dtype, version):
    case_code, token_count, input_rank, loc_dtype, scattered, zero_group = case
    key_prefix = (token_count, 1) if input_rank == 3 else (token_count,)
    yield BenchmarkCasePlan(
        shape={
            "kv_buffer": (storage_rows(token_count, scattered), 1, 528),
            "loc": (token_count,),
            "k_nope": (*key_prefix, 512),
            "k_rope": (*key_prefix, 0),
        },
        params=dict(
            case_code=case_code,
            version=version,
            loc_dtype=loc_dtype,
            scattered=scattered,
            zero_group=zero_group,
        ),
        builder_args=(case,),
    )


def _run_initial_store(cache, locations, keys_nope, keys_rope):
    # GCU caps grid.x at 65535; split long token ranges.
    if flaggems_sglang.vendor_name == "enflame" and locations.numel() > 65535:
        token_count = locations.numel()
        for start in range(0, token_count, 65535):
            end = min(start + 65535, token_count)
            triton_baseline(
                cache,
                locations[start:end],
                keys_nope[start:end],
                keys_rope[start:end],
            )
        return None
    return triton_baseline(cache, locations, keys_nope, keys_rope)


@pytest.mark.quantize_k_cache_direct_store
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_perf_quantize_k_cache_direct_store(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    bench = _DirectStoreBenchmark(
        op_name=OP_NAME,
        torch_op=_run_initial_store,
        case_fn=partial(_case_fn, version=version),
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.bfloat16],
        shapes=BENCHMARK_CASES,
        shape_desc="case, tokens, input rank, location dtype, padded/scattered, zero group",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

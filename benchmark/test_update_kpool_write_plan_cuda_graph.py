# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3-Flash write-plan workloads, timed against the project's generic op."""

from typing import NamedTuple

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.update_kpool_write_plan_cuda_graph import (
    update_kpool_write_plan_cuda_graph as original,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark

# Both official checkpoints use the same integer write-plan contract.
FLASH_CHECKPOINTS = ("zai-org/GLM-5.3-Flash", "zai-org/GLM-5.3-Flash-BF16")
FLASH_MAX_CONTEXT = 1_048_576
KPOOL = 4
PAGE_SIZE = 64
SLOTS = PAGE_SIZE // KPOOL
SPEC_MODES = ("target_verify", "draft_extend_v2")


class Case(NamedTuple):
    mode: str
    batch: int
    n: int
    context: int = 32768
    graph: bool = True
    padding: int = 0

    @property
    def pages(self):
        # Graph uses req_to_token width, eager uses this batch's max KV length.
        draft = self.n if self.mode in SPEC_MODES else 0
        extra = 4 + draft if self.graph else 0
        return (self.context + extra + PAGE_SIZE - 1) // PAGE_SIZE

    @property
    def count(self):
        return (self.n + KPOOL - 1) // KPOOL

    @property
    def tensor_shapes(self):
        bs, n = self.batch, self.n
        per_q = self.mode in SPEC_MODES
        count = self.count
        # Project kernels read column group*K and divide the page number by K.
        cols = self.pages * KPOOL
        return {
            "write_start": (bs,),
            "req_pool_indices": (bs,),
            "real_page_table": (bs * n, cols),
            "req_out": (bs,),
            "write_start_out": (bs,),
            "tail_logical_start_out": (bs,),
            "write_loc_out": (bs, count),
            "pool_seqlens_per_q_out": (bs * n,) if per_q else None,
            "seqlens_per_q_out": (bs * n,) if per_q else None,
        }


# Unified serving-focused GLM-5.3-Flash MTP + EAGLE write-plan workloads
# (following benchmark/test_prepare_decode_metadata.py). Small/boundary
# micro-batches (bs=1,2,4 and n=4,5) live in tests/test_update_kpool_write_plan_cuda_graph.py.
SHAPES = (
    [
        # 32K speculative decode (MTP n=6,9 and EAGLE tree verify/draft_extend n=12,16,24,32).
        Case(mode, bs, n)
        for mode in SPEC_MODES
        for n in (6, 9, 12, 16, 24, 32)
        for bs in (16, 32, 64, 128, 256)
    ]
    + [
        # 1M full model capacity across decode, speculative MTP/EAGLE, eager, and padded buckets.
        Case("decode", bs, 1, FLASH_MAX_CONTEXT)
        for bs in (16, 64)
    ]
    + [
        Case(mode, bs, n, FLASH_MAX_CONTEXT)
        for mode in SPEC_MODES
        for n in (6, 9, 16, 24, 32)
        for bs in (16, 48)
    ]
    + [
        Case("target_verify", 16, 16, FLASH_MAX_CONTEXT, graph=False),
        Case("draft_extend_v2", 16, 24, FLASH_MAX_CONTEXT, padding=1),
    ]
    + [
        # 32K high-concurrency decode.
        Case("decode", bs, 1)
        for bs in (64, 128, 256, 512, 1024)
    ]
    + [
        # 32K padded graph buckets.
        Case(mode, 32, n, padding=1)
        for mode, n in (
            ("decode", 1),
            ("target_verify", 16),
            ("draft_extend_v2", 16),
        )
    ]
    + [
        # 128K eager layouts.
        Case(mode, 32, n, 131072, graph=False)
        for mode, n in (
            ("decode", 1),
            ("target_verify", 16),
            ("draft_extend_v2", 24),
        )
    ]
)


def _input_fn(shape, cur_dtype, device):
    case = Case(*shape)
    shapes = case.tensor_shapes
    bs, n = case.batch, case.n
    active = bs - case.padding
    # Same synthetic seq_lens for graph verify and v2. Verify starts at
    # committed length, v2 at seq_lens-N, decode at seq_lens-1.
    offset = 0 if case.mode == "target_verify" else n
    longest = (
        case.context - PAGE_SIZE - 1
        if case.graph
        else case.context - n + offset
    )
    rows = torch.arange(bs, device=device, dtype=cur_dtype)
    seq_lens = longest - (rows * 997) % (longest - n)
    if case.graph and case.context == FLASH_MAX_CONTEXT:
        # Graph capacity is shared. Only one request approaches the limit.
        seq_lens[1:] = 32768 - ((rows[1:] * 997 - 1) % (32767 - n) + 1)
    # Eagle v2 pads seq_lens to N+K, the standard NSA runner pads to 1.
    seq_lens[active:] = n + KPOOL if case.mode == "draft_extend_v2" else 1
    requests = (rows.long() * 7 + 17) % 512 + 1
    requests[active:] = 0

    # Encode each synthetic packed page p as K consecutive token pages
    # [K*p, ..., K*p+K-1]. Materialize identical rows per request before timing.
    cols = shapes["real_page_table"][1]
    pages = torch.arange(bs * cols, device=device, dtype=torch.int32).view(
        bs, cols
    )
    pages += KPOOL
    pages[active:] = 0
    inputs = dict(
        write_start=seq_lens - offset,
        req_pool_indices=requests,
        real_page_table=pages.repeat_interleave(n, dim=0),
        kpool=KPOOL,
        num_draft_tokens=n,
        index_page_size=SLOTS,
    )
    for name, dims in shapes.items():
        if name.endswith("_out"):
            dtype = (
                torch.int64
                if name in ("req_out", "write_loc_out")
                else torch.int32
            )
            inputs[name] = (
                torch.full(dims, -777, device=device, dtype=dtype)
                if dims is not None
                else None
            )
    yield (inputs,)


def _case_fn(shape, cur_dtype):
    case = Case(*shape)
    shapes = case.tensor_shapes
    yield BenchmarkCasePlan(
        shape=shapes,
        params={
            "configuration": shape,
            "model_configs": FLASH_CHECKPOINTS,
            "max_position_embeddings": FLASH_MAX_CONTEXT,
            "scenario": case.mode,
            "layout": "graph" if case.graph else "eager",
            "active_batch": case.batch - case.padding,
            "triton_path": (
                "direct" if case.count > 1 else "single_close_fallback"
            ),
            "kpool": KPOOL,
            "num_draft_tokens": case.n,
            "max_closed_pools": case.count,
            "page_size": PAGE_SIZE,
            "index_page_size": SLOTS,
            "context_len": case.context,
            "installed_page_table_cols": case.pages,
            "real_page_table_stride_0": shapes["real_page_table"][1],
            "write_loc_stride_0": case.count,
            "write_start_dtype": str(cur_dtype),
            "page_table_dtype": "torch.int32",
            "request_and_location_dtype": "torch.int64",
            "baseline": "verbatim_generic_sglang",
            "source_commit": "f534dbaeb2d07c67951d905c628d2888e1ca1673",
            "workload_commit": "bc3ca56c50b1755d5fafa6edee7ce55b6c5a1eb5",
        },
        builder_args=(shape,),
    )


@pytest.mark.update_kpool_write_plan_cuda_graph
def test_perf_update_kpool_write_plan_cuda_graph():
    bench = OpBenchmark(
        op_name="update_kpool_write_plan_cuda_graph",
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=SHAPES,
        shape_desc="mode, bs, draft_tokens, context_len, graph_layout, padding",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

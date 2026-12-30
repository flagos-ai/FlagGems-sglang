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

"""Benchmark KPool multi-decode plans against the original Triton op."""

from typing import NamedTuple

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.update_kpool_write_plan_cuda_graph_multi_decode import (
    update_kpool_write_plan_cuda_graph_multi_decode as original,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark


class Case(NamedTuple):
    suite: str
    name: str
    bs: int
    plans: int
    pool: int
    slots: int
    max_ctx: int
    stride_pad: int
    pattern: str

    @property
    def page_size(self):
        return self.pool * self.slots

    @property
    def num_pages(self):
        return self.max_ctx // self.page_size + 2


# Name, batch, plans, pool, slots per page, context, row padding, pattern.
CORE_CASES = (
    ("glm53f_sglang_p64_bs1_3p", 1, 3, 4, 16, 8192, 0, "reason_1k8k"),
    ("glm53f_sglang_p64_bs8_3p", 8, 3, 4, 16, 32768, 0, "mixed_agentic"),
    ("glm53f_sglang_p64_bs16_4p", 16, 4, 4, 16, 32768, 0, "mixed_agentic"),
    ("glm53f_sglang_p64_bs32_3p", 32, 3, 4, 16, 65536, 0, "coding_swebench"),
    ("glm53f_sglang_p64_bs64_4p", 64, 4, 4, 16, 65536, 0, "mixed_agentic"),
    ("glm53f_sglang_p64_bs128_3p", 128, 3, 4, 16, 131072, 0, "long_128k"),
    ("glm53f_sglang_p64_bs160_4p", 160, 4, 4, 16, 131072, 0, "long_128k"),
    ("inferx_chat_1k1k_bs64_3p", 64, 3, 4, 16, 4096, 0, "chat_1k1k"),
    ("inferx_reason_1k8k_bs32_4p", 32, 4, 4, 16, 16384, 0, "reason_1k8k"),
    ("inferx_summ_8k1k_bs128_3p", 128, 3, 4, 16, 16384, 0, "summ_8k1k"),
    ("dynamo_pd_decode_bs256_3p", 256, 3, 4, 16, 65536, 0, "mixed_agentic"),
    ("dynamo_pd_decode_bs512_4p", 512, 4, 4, 16, 65536, 0, "mixed_agentic"),
    ("pd_decode_extreme_bs1024_4p", 1024, 4, 4, 16, 32768, 0, "mixed_agentic"),
    ("glm53f_1m_p64_bs16_4p", 16, 4, 4, 16, 1048576, 0, "ultra_1m"),
    ("cg_bucket_bs12_3p", 12, 3, 4, 16, 32768, 0, "mixed_agentic"),
    ("cg_bucket_bs24_4p", 24, 4, 4, 16, 65536, 0, "coding_swebench"),
    ("cg_bucket_bs48_3p", 48, 3, 4, 16, 65536, 0, "coding_swebench"),
    ("strided_pool_bs64_4p", 64, 4, 4, 16, 16384, 1790, "reason_1k8k"),
    ("glm53f_vllm_p128_bs16_3p", 16, 3, 4, 32, 133120, 0, "long_128k"),
    ("glm53f_vllm_p128_bs64_3p", 64, 3, 4, 32, 133120, 0, "long_128k"),
    ("glm53f_vllm_p128_bs256_4p", 256, 4, 4, 32, 133120, 0, "long_128k"),
    ("glm53f_1m_p256_bs4_4p", 4, 4, 4, 64, 1048576, 0, "ultra_1m"),
    ("glm53f_1m_p256_bs32_3p", 32, 3, 4, 64, 1048576, 0, "ultra_1m"),
    ("glm53f_256k_p256_bs128_4p", 128, 4, 4, 64, 262144, 0, "long_256k"),
    ("vllm_compact_p16_bs64_3p", 64, 3, 4, 4, 16384, 0, "reason_1k8k"),
    ("vllm_compact_p32_bs128_4p", 128, 4, 4, 8, 32768, 0, "coding_swebench"),
    ("kpool8_p64_bs128_3p", 128, 3, 8, 8, 131072, 0, "long_128k"),
    ("nonpow2_slots12_bs96_4p", 96, 4, 4, 12, 49152, 0, "coding_swebench"),
)


SHAPES = [Case("core", *case) for case in CORE_CASES]


_PATTERN_RANGES = {
    "chat_1k1k": (512, 2048),
    "reason_1k8k": (2048, 16383),
    "summ_8k1k": (7680, 9216),
    "coding_swebench": (8192, 65535),
    "mixed_agentic": (512, 65535),
    "long_128k": (16384, 131071),
    "long_256k": (65536, 262143),
    "ultra_1m": (131072, 1048575),
}


def build_write_starts(
    bs, max_ctx, pool_size, slots_per_page, pattern, dtype, device
):
    """Shift deterministic positions towards pool and page boundaries."""
    if bs == 0:
        return torch.empty((0,), dtype=dtype, device=device)
    hi_cap = max(0, max_ctx - 1)
    if pattern == "uniform_edge":
        return torch.full((bs,), hi_cap, dtype=dtype, device=device)

    page_tokens = pool_size * slots_per_page
    lo, hi = (
        (0, hi_cap) if pattern == "full_span" else _PATTERN_RANGES[pattern]
    )
    hi = min(hi, hi_cap)
    lo = min(lo, hi)

    # The ranges define the anchors. Clamp the shifted positions to max_ctx.
    offsets = (
        0,
        1,
        max(0, pool_size - 1),
        pool_size,
        max(0, page_tokens - 1),
        page_tokens,
        page_tokens + 1,
        page_tokens + max(1, pool_size - 1),
    )
    vals = []
    span = max(1, hi - lo)
    for i in range(bs):
        pos = lo + (span * (i + 1)) // bs
        aligned = (pos // page_tokens) * page_tokens
        cand = aligned + offsets[i % len(offsets)]
        vals.append(min(hi_cap, max(0, cand)))
    return torch.tensor(vals, dtype=dtype, device=device)


def _case_fn(shape, cur_dtype):
    case = Case(*shape)
    yield BenchmarkCasePlan(
        shape={"real_page_table": (case.bs, case.num_pages)},
        params={
            "suite": case.suite,
            "name": case.name,
            "batch_size": case.bs,
            "plan_count": case.plans,
            "pool_size": case.pool,
            "slots_per_page": case.slots,
            "page_size": case.page_size,
            "max_ctx": case.max_ctx,
            "stride_0": case.num_pages + case.stride_pad,
            "pattern": case.pattern,
        },
        builder_args=(shape,),
    )


def _input_fn(shape, cur_dtype, device):
    case = Case(*shape)
    bs = case.bs
    rows = torch.arange(bs, device=device, dtype=cur_dtype)
    cols = torch.arange(
        case.num_pages + case.stride_pad, device=device, dtype=cur_dtype
    )
    pages = (cols[None, :] * bs + rows[:, None] + 1).contiguous()
    pages = pages[:, : case.num_pages]
    starts = build_write_starts(
        bs,
        case.max_ctx,
        case.pool,
        case.slots,
        case.pattern,
        cur_dtype,
        device,
    )
    requests = (bs - 1 - rows).to(torch.int64)
    outputs = [
        torch.empty(bs, dtype=dtype, device=device)
        for _ in range(case.plans)
        for dtype in (torch.int64, cur_dtype, cur_dtype, torch.int64)
    ]
    kwargs = {"pool_size": case.pool, "slots_per_page": case.slots}
    yield starts, requests, pages, *outputs, kwargs


@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_perf_update_kpool_write_plan_cuda_graph_multi_decode():
    bench = OpBenchmark(
        op_name="update_kpool_write_plan_cuda_graph_multi_decode",
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.int32],
        shapes=SHAPES,
        shape_desc=(
            "suite, name, bs, plan_count, pool_size, slots_per_page, "
            "max_ctx, stride_pad, pattern"
        ),
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

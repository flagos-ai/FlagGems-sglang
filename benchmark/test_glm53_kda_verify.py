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

import pytest
import torch

import flaggems_sglang

from .attri_util import KDA_SHORT_VERIFY_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_kda_verify"


def _input_fn(shape, cur_dtype, device):

    rows, heads = shape
    q, k, v, a = (
        torch.randn((rows * 4, heads, 128), dtype=cur_dtype, device=device)
        * 0.25
        for _ in range(4)
    )
    slots = torch.arange(rows, dtype=torch.int32, device=device)
    yield dict(
        alog=torch.zeros(heads, device=device),
        bias=torch.zeros((heads, 128), device=device),
        q=q,
        k=k,
        v=v,
        a=a,
        beta=torch.zeros((rows * 4, heads), dtype=cur_dtype, device=device),
        source=torch.randn((rows, heads, 128, 128), device=device) * 0.1,
        src_ids=slots,
        edges=torch.arange(rows + 1, dtype=torch.int32, device=device) * 4,
        scratch=torch.empty((rows, 4, heads, 128, 128), device=device),
        dst_ids=slots,
        lower_bound=-5.0,
    )


def _packed_step(alog, bias, q, k, v, a, beta, state, lower_bound):
    q, k, v, a, beta = (x.float() for x in (q, k, v, a, beta))
    q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * (128**-0.5)
    k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    decay = (lower_bound * (alog.exp()[:, None] * (a + bias)).sigmoid()).exp()
    state = state * decay.unsqueeze(-2)
    correction = (
        v - (state * k.unsqueeze(-2)).sum(-1)
    ) * beta.sigmoid().unsqueeze(-1)
    state = state + correction.unsqueeze(-1) * k.unsqueeze(-2)
    return (state * q.unsqueeze(-2)).sum(-1).bfloat16(), state


def _packed_reference(
    alog,
    bias,
    q,
    k,
    v,
    a,
    beta,
    source,
    src_ids,
    edges,
    scratch,
    dst_ids,
    lower_bound,
):
    # This benchmark uses four live tokens per request and identity slot maps.
    rows, heads = source.shape[:2]
    args = [x.reshape(rows, 4, heads, -1) for x in (q, k, v, a)]
    beta = beta.reshape(rows, 4, heads)
    out = torch.empty_like(q).reshape(rows, 4, heads, 128)
    state = source
    for slot in range(4):
        out[:, slot], state = _packed_step(
            alog,
            bias,
            *(x[:, slot] for x in args),
            beta[:, slot],
            state,
            lower_bound,
        )
        scratch[:, slot].copy_(state)
    return out.reshape_as(q)


@pytest.mark.glm53_kda_verify
def test_perf_glm53_kda_verify():
    if flaggems_sglang.vendor_name != "ascend":
        pytest.skip("ascend operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=_packed_reference,
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=KDA_SHORT_VERIFY_SHAPES,
        shape_desc="requests, heads",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

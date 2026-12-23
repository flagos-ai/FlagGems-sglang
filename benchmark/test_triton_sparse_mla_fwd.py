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

"""Benchmark for dsa/triton_sparse_mla_fwd."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.testing.device_utils import narrow_cast
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

_DIM = 576
_D_V = 512
_HEADS = 16
_NUM_PAGES = 8192
# (seq, topk) — 16 heads, 8192 pages. The baseline autotunes on
# (topk, heads, dim), so the first call on a new shape pauses to tune.
SHAPES = [(seq, topk) for seq in (1, 16, 128) for topk in (128, 512, 2048)]
MORE_SHAPES = [(4, 64), (64, 256), (32, 128)]


def _input_fn(shape, cur_dtype, device):
    seq, topk = shape
    g = create_generator(device, seed=0)
    # torch_gcu rejects a CPU generator paired with a device randn.
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else device

    def _to_fp8(t):
        # aclnnInplaceCopy lacks an fp8e4m3fn kernel on Ascend; narrow_cast
        # routes that cast through CPU and keeps the bytes intact via uint8.
        return narrow_cast(t, cur_dtype)

    def _q(width):
        t = _to_fp8(
            0.5
            * torch.randn(
                seq,
                _HEADS,
                width,
                dtype=torch.float32,
                device=src,
                generator=g,
            )
        )
        return t.to(device) if src != device else t

    kv = _to_fp8(
        0.5
        * torch.randn(
            _NUM_PAGES,
            1,
            _DIM,
            dtype=torch.float32,
            device=src,
            generator=g,
        )
    )
    if src != device:
        kv = kv.to(device)
    idx = torch.randint(
        0,
        _NUM_PAGES,
        (seq, 1, topk),
        device=src,
        generator=g,
        dtype=torch.int32,
    )
    if src != device:
        idx = idx.to(device)
    yield dict(
        q_nope=_q(_D_V),
        q_rope=_q(_DIM - _D_V),
        kv=kv,
        indices=idx,
        sm_scale=(_DIM**-0.5),
        d_v=_D_V,
    )


@pytest.mark.triton_sparse_mla_fwd
def test_perf_triton_sparse_mla_fwd():
    gems_op = flaggems_sglang.get_op("triton_sparse_mla_fwd")
    if gems_op is None:
        pytest.skip("dsa/triton_sparse_mla_fwd not implemented yet")
    bench = OpBenchmark(
        op_name="triton_sparse_mla_fwd",
        torch_op=get_reference("triton_sparse_mla_fwd"),
        input_fn=_input_fn,
        dtypes=[torch.float8_e4m3fn],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="seq, topk",
    )
    bench.set_gems(gems_op)
    bench.run()

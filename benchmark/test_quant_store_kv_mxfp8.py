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

"""Benchmark for quantization/quant_store_kv_mxfp8."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

_PAGE = 128
# (t, nkv)
SHAPES = [(t, nkv) for t in (16, 128, 1024, 4096) for nkv in (1, 2)]
MORE_SHAPES = [(16, 1), (512, 2)]


def _input_fn(shape, cur_dtype, device):
    t, nkv = shape
    d = 128
    num_pages = max(2, t // _PAGE + 1)
    g = create_generator(device, seed=0)
    # torch_gcu rejects a CPU generator paired with a device randn.
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else device
    k = torch.randn(
        t, nkv, d, dtype=torch.float32, device=src, generator=g
    ).to(cur_dtype)
    v = torch.randn(
        t, nkv, d, dtype=torch.float32, device=src, generator=g
    ).to(cur_dtype)
    if src != device:
        k = k.to(device)
        v = v.to(device)
    if flaggems_sglang.vendor_name == "enflame":
        cpu_g = torch.Generator(device="cpu").manual_seed(0)
        slots = torch.randperm(num_pages * _PAGE, generator=cpu_g)[:t].to(
            device
        )
    else:
        slots = torch.randperm(num_pages * _PAGE, generator=g, device=device)[
            :t
        ]
    loc = slots.to(torch.int32)
    sf = d // 32
    k_cache = torch.zeros(
        (num_pages * _PAGE, nkv, d), dtype=torch.int8, device=device
    ).view(torch.float8_e4m3fn)
    v_cache = torch.zeros_like(k_cache.view(torch.int8)).view(
        torch.float8_e4m3fn
    )
    sfk = torch.zeros(
        (num_pages, nkv, 32, _PAGE // 32, sf), dtype=torch.uint8, device=device
    )
    sfv = torch.zeros_like(sfk)
    yield dict(
        k=k.contiguous(),
        v=v.contiguous(),
        loc=loc,
        k_cache=k_cache,
        v_cache=v_cache,
        sfk=sfk,
        sfv=sfv,
        page_size=_PAGE,
    )


@pytest.mark.quant_store_kv_mxfp8
def test_perf_quant_store_kv_mxfp8():
    gems_op = flaggems_sglang.get_op("quant_store_kv_mxfp8")
    if gems_op is None:
        pytest.skip("quantization/quant_store_kv_mxfp8 not implemented yet")
    torch_op = get_reference("quant_store_kv_mxfp8")
    if flaggems_sglang.vendor_name == "enflame":
        reference = torch_op

        def _cpu_reference(**kwargs):
            cpu_kwargs = {
                key: value.cpu() if isinstance(value, torch.Tensor) else value
                for key, value in kwargs.items()
            }
            return tuple(
                value.to(kwargs["k_cache"].device)
                for value in reference(**cpu_kwargs)
            )

        torch_op = _cpu_reference
    bench = OpBenchmark(
        op_name="quant_store_kv_mxfp8",
        torch_op=torch_op,
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="t, nkv",
    )
    bench.set_gems(gems_op)
    bench.run()

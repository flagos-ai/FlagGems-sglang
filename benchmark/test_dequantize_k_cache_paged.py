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

"""Benchmark for dsa/dequantize_k_cache_paged."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.testing.device_utils import narrow_cast
from flaggems_sglang.utils.rng_utils import create_generator

from .op_benchmark import OpBenchmark

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_DIM_NOPE, _DIM_ROPE = 512, 64


def _build_quant_k_cache(num_tokens, device, group_size=128, seed=0):
    """Pack [512 nope fp8 | 4 fp32 scales | 64 bf16 rope] into one fp8 row."""
    if flaggems_sglang.vendor_name == "enflame":
        g = torch.Generator(device=device).manual_seed(seed)
    else:
        g = create_generator(device, seed=seed)
    k_nope = (
        2 * torch.randn(num_tokens, _DIM_NOPE, generator=g, device=device)
    ).to(torch.bfloat16)
    k_rope = torch.randn(num_tokens, _DIM_ROPE, generator=g, device=device).to(
        torch.bfloat16
    )
    num_tiles = _DIM_NOPE // group_size

    buf = torch.empty(
        num_tokens,
        _DIM_NOPE + num_tiles * 4 + _DIM_ROPE * 2,
        dtype=torch.uint8,
        device=device,
    )
    nope_s = buf[:, _DIM_NOPE : _DIM_NOPE + num_tiles * 4].view(torch.float32)
    rope = buf[:, _DIM_NOPE + num_tiles * 4 :].view(torch.bfloat16)
    rope[:] = k_rope

    for t in range(num_tiles):
        lo = t * group_size
        hi = lo + group_size
        tile = k_nope[:, lo:hi].float()
        scale = (tile.abs().amax(dim=-1) / _FP8_MAX).clamp(min=1e-12)
        nope_s[:, t] = scale
        # fp8-typed stores into strided slices fail on the NPU; write the
        # quantized bytes into the uint8 buffer directly.
        if flaggems_sglang.vendor_name == "enflame":
            buf[:, lo:hi] = (
                (tile / scale.unsqueeze(-1))
                .cpu()
                .to(_FP8_DTYPE)
                .view(torch.uint8)
                .to(device)
            )
        else:
            buf[:, lo:hi] = narrow_cast(
                tile / scale.unsqueeze(-1), _FP8_DTYPE
            ).view(torch.uint8)

    return buf.view(_FP8_DTYPE)


_NUM_BLOCKS = 2048
# (num_tokens,) — 2048 cache blocks, group_size fixed at 128.
SHAPES = [(t,) for t in (1, 128, 2048, 8192)]
MORE_SHAPES = [(37,), (256,), (4096,)]


def _input_fn(shape, cur_dtype, device):
    (num_tokens,) = shape
    cache = _build_quant_k_cache(_NUM_BLOCKS, device).unsqueeze(1)
    if flaggems_sglang.vendor_name == "enflame":
        g = torch.Generator(device=device).manual_seed(1)
    else:
        g = create_generator(device, seed=1)
    page_table = torch.randint(
        0,
        _NUM_BLOCKS,
        (num_tokens,),
        generator=g,
        device=device,
        dtype=torch.int32,
    )
    yield dict(
        quant_k_cache=cache,
        page_table_1_flattened=page_table,
        group_size=128,
    )


@pytest.mark.dequantize_k_cache_paged
def test_perf_dequantize_k_cache_paged():
    gems_op = flaggems_sglang.get_op("dequantize_k_cache_paged")
    if gems_op is None:
        pytest.skip("dsa/dequantize_k_cache_paged not implemented yet")
    bench = OpBenchmark(
        op_name="dequantize_k_cache_paged",
        torch_op=get_reference("dequantize_k_cache_paged"),
        input_fn=_input_fn,
        dtypes=[torch.float8_e4m3fn],
        shapes=SHAPES,
        more_shapes=MORE_SHAPES,
        shape_desc="num_tokens",
    )
    bench.set_gems(gems_op)
    bench.run()

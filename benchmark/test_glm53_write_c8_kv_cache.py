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
from flaggems_sglang.reference.glm53_write_c8_kv_cache import pack_records

from .attri_util import GLM53_C8_WRITE_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_write_c8_kv_cache"


def _input_fn(shape, cur_dtype, device):
    tokens, row_tile, stride = shape
    blocks = (tokens + row_tile - 1) // row_tile
    latent = torch.randn((tokens, 512), dtype=cur_dtype, device=device)
    cache = torch.empty(
        (blocks * row_tile * max(stride, 1), 656),
        dtype=torch.int8,
        device=device,
    )
    if stride < 0:
        generator = torch.Generator().manual_seed(7)
        block_slots = (
            torch.randperm(blocks, dtype=torch.int32, generator=generator).to(
                device
            )
            * row_tile
        )
    else:
        block_slots = (
            torch.arange(blocks, dtype=torch.int32, device=device)
            * stride
            * row_tile
        )
    yield dict(
        latent=latent, block_slots=block_slots, cache=cache, row_tile=row_tile
    )


def _pack_and_scatter(latent, block_slots, cache, *, row_tile):
    # Benchmarks use only live blocks. The independent test reference also
    # covers negative sentinels, which would require dynamic filtering here.
    rows = latent.shape[0]
    offsets = torch.arange(row_tile, dtype=torch.int64, device=latent.device)
    slots = (block_slots.long()[:, None] + offsets).flatten()[:rows]
    cache.index_copy_(0, slots, pack_records(latent))


@pytest.mark.glm53_write_c8_kv_cache
def test_perf_glm53_write_c8_kv_cache():
    if flaggems_sglang.vendor_name != "ascend":
        pytest.skip("Ascend operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=_pack_and_scatter,
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=GLM53_C8_WRITE_SHAPES,
        shape_desc="tokens, rows_per_block, block_stride",
    )
    bench.set_gems(flaggems_sglang.get_op(OP))
    bench.run()

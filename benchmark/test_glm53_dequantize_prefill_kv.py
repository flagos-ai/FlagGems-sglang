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
from flaggems_sglang.reference import get_reference

from .attri_util import GLM53_PREFILL_KV_SHAPES
from .op_benchmark import OpBenchmark

OP = "glm53_dequantize_prefill_kv"


def _input_fn(shape, cur_dtype, device):
    rows, tile_rows = shape
    payload = torch.empty((1024, 1, 528), dtype=torch.uint8, device=device)
    payload[:, :, :512].fill_(56)  # E4M3FN encoding of 1.0.
    payload[:, :, 512:].view(torch.float32).fill_(0.125)
    slots = torch.arange(rows, dtype=torch.int32, device=device) % 1024
    yield dict(
        packed=payload.view(torch.float8_e4m3fn),
        physical=slots,
        tile_rows=tile_rows,
    )


@pytest.mark.glm53_dequantize_prefill_kv
def test_perf_glm53_dequantize_prefill_kv():
    if flaggems_sglang.vendor_name != "hygon":
        pytest.skip("Hygon operator")
    bench = OpBenchmark(
        op_name=OP,
        torch_op=get_reference(OP),
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
        shapes=GLM53_PREFILL_KV_SHAPES,
        shape_desc="rows, tile_rows",
    )
    bench.set_gems(flaggems_sglang.get_op(OP))
    bench.run()

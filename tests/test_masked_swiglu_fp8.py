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

from flaggems_sglang.reference import get_reference

from ._glm53_fp8_moe import musa_ops, replay_with_updates


@pytest.mark.masked_swiglu_fp8
@pytest.mark.parametrize(
    "shape,limit,keep_fp32",
    [
        ((4, 7, 384), 10.0, False),
        ((36, 64, 2048), None, False),
        ((36, 320, 2048), 10.0, True),
    ],
)
def test_masked_swiglu_fp8(shape, limit, keep_fp32):
    (op,) = musa_ops("masked_swiglu_fp8")
    experts, tokens, hidden = shape
    row = torch.arange(2 * hidden).remainder(19).float().sub_(9).mul_(1.5)
    host = row.bfloat16().expand(experts, tokens, -1).contiguous()
    data = host.to("musa")
    active = torch.zeros(experts, dtype=torch.int32, device="musa")

    status = torch.empty(1, dtype=torch.int32, device="musa")

    def forward():
        return op(
            data,
            active,
            swiglu_limit=limit,
            keep_fp32=keep_fp32,
            validation_status=status,
        )

    def step(index, graph, output):
        counts = (torch.arange(experts) + index * 3).remainder(tokens + 1)
        counts[-1] = tokens
        active.copy_(counts.to(torch.int32))
        if index == 2:
            active[0] = tokens + 1
            counts[0] = 0
        current = (
            host if index == 0 else (host.roll(13, dims=-1) * -0.5).bfloat16()
        )
        data.copy_(current)
        quant, scales = output
        quant.view(torch.uint8).fill_(127)
        scales.fill_(float("nan"))
        graph.replay()
        assert status.item() == (1 if index == 2 else 0)
        reference = get_reference("masked_swiglu_fp8")
        expected, expected_scale = reference(
            current, counts, swiglu_limit=limit, keep_fp32=keep_fp32
        )
        expected = expected.view(torch.uint8)
        live = torch.arange(tokens)[None, :] < counts[:, None]
        assert scales.stride() == (tokens * (hidden // 128), 1, tokens)
        torch.testing.assert_close(
            quant.view(torch.uint8).cpu()[live], expected[live], rtol=0, atol=0
        )
        torch.testing.assert_close(
            scales.cpu()[live], expected_scale[live], rtol=1e-6, atol=1e-10
        )

    replay_with_updates(forward, step, replays=3)
    active[0] = tokens + 1
    with pytest.raises(ValueError, match="active count"):
        forward()


@pytest.mark.masked_swiglu_fp8
def test_bounded_dispatch_produces_live_rows_for_a_graph_consumer():
    (op,) = musa_ops("masked_swiglu_fp8_from_bounded_dispatch")
    experts, tokens, hidden = 4, 16, 384
    row = torch.arange(2 * hidden).remainder(19).float().sub_(9)
    host = row.bfloat16().expand(experts, tokens, -1).contiguous()
    data = host.to("musa")
    counts = torch.zeros(experts, dtype=torch.int32, device="musa")
    rows = torch.arange(tokens, device="musa")
    expected_dtype = torch.float32

    def forward():
        quant, scale = op(data, counts, swiglu_limit=10.0)
        live = rows[None, :] < counts[:, None]
        visible = torch.where(live[:, :, None], quant.to(expected_dtype), 0.0)
        return quant, scale, visible.sum(dim=(1, 2))

    def step(index, graph, output):
        current = host if index == 0 else (host.roll(9, dims=-1) * -0.5)
        lengths = torch.tensor([0, 9, 6, tokens], dtype=torch.int32).roll(
            index
        )
        counts.copy_(lengths)
        data.copy_(current)
        quant, scale, reduced = output
        quant.view(torch.uint8).fill_(127)
        scale.fill_(float("nan"))
        reduced.fill_(-2237)
        graph.replay()
        ref = get_reference("masked_swiglu_fp8")
        expected, expected_scale = ref(current, lengths, swiglu_limit=10.0)
        live = torch.arange(tokens)[None, :] < lengths[:, None]
        masked = torch.where(live[:, :, None], expected.float(), 0.0)
        torch.testing.assert_close(
            quant.view(torch.uint8).cpu()[live],
            expected.view(torch.uint8)[live],
            rtol=0,
            atol=0,
        )
        assert (quant.view(torch.uint8).cpu()[~live] == 127).all()
        assert scale.cpu()[~live].isnan().all()
        torch.testing.assert_close(
            scale.cpu()[live], expected_scale[live], rtol=1e-6, atol=1e-10
        )
        torch.testing.assert_close(reduced.cpu(), masked.sum(dim=(1, 2)))

    replay_with_updates(forward, step, replays=2)

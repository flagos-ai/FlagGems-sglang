# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference

pytestmark = [
    pytest.mark.dequantize_dsa_fa3_kv,
    pytest.mark.skipif(
        flaggems_sglang.device != "musa", reason="MUSA packed KV kernel"
    ),
]


def _kernel():
    op = flaggems_sglang.get_op("dequantize_dsa_fa3_kv")
    assert op is flaggems_sglang.dequantize_dsa_fa3_kv
    assert "._mthreads.ops." in op.__module__
    return op


def _packed_cache(capacity, width):
    values = torch.randn(
        capacity, 1, width, generator=torch.Generator().manual_seed(24)
    ).to(torch.float8_e4m3fn)
    scales = torch.linspace(0.125, 2.0, capacity * (width // 128)).reshape(
        capacity, 1, width // 128
    )
    return torch.cat(
        (values.view(torch.uint8), scales.view(torch.uint8)), dim=-1
    ).view(torch.float8_e4m3fn)


@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_dequantize_dsa_fa3_kv(width, dtype):
    cache = _packed_cache(11, width)
    ids = torch.tensor([0, 10, -1, 5, 11, 2, 5], dtype=dtype)
    expected = get_reference("dequantize_dsa_fa3_kv")(cache, ids)
    device = flaggems_sglang.device
    actual = _kernel()(cache.to(device), ids.to(device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_empty_slots_and_invalid_out():
    device = flaggems_sglang.device
    cache = _packed_cache(11, 256).to(device)
    ids = torch.empty((0,), dtype=torch.int32, device=device)
    op = _kernel()
    assert op(cache, ids).shape == (0, 1, 256)
    bad = torch.full((1, 1, 256), 7, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="dequantization output"):
        op(cache, ids, output=bad)
    assert torch.all(bad == 7)


def test_dequantize_dsa_fa3_kv_graph_replay():
    device = flaggems_sglang.device
    backend = torch.get_device_module(device)
    graph = backend.MUSAGraph()
    cache = _packed_cache(13, 512)
    source = torch.tensor([0, -1, 9, 10, 2, 13, 6], dtype=torch.int32)
    indices = source.to(device)
    packed = cache.to(device)
    active = torch.tensor([4], dtype=torch.int32, device=device)
    out = torch.full((7, 1, 512), -37, dtype=torch.bfloat16, device=device)
    dense = torch.full_like(indices, -19)
    op = _kernel()
    op(
        packed,
        indices,
        output=out,
        dense_page_table=dense,
        active_count=active,
    )
    with backend.graph(graph):
        assert (
            op(
                packed,
                indices,
                output=out,
                dense_page_table=dense,
                active_count=active,
            )
            is out
        )

    for ids, count in ((source, 4), (torch.flip(source, (0,)), 6)):
        indices.copy_(ids)
        active.fill_(count)
        out.fill_(-37)
        dense.fill_(-19)
        graph.replay()
        expected = torch.full((7, 1, 512), -37, dtype=torch.bfloat16)
        expected_dense = torch.full_like(ids, -19)
        get_reference("dequantize_dsa_fa3_kv")(
            cache,
            ids,
            output=expected,
            dense_page_table=expected_dense,
            active_count=torch.tensor([count], dtype=torch.int32),
        )
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(dense.cpu(), expected_dense, rtol=0, atol=0)


@pytest.mark.parametrize("width", [256, 512])
def test_graph_padding_does_not_read_physical_slot_zero(width):
    device = flaggems_sglang.device
    backend = torch.get_device_module(device)
    cache = _packed_cache(3, width)
    scales = cache.view(torch.uint8)[..., width:].view(torch.float32)
    scales[0].fill_(float("nan"))
    ids = torch.tensor([-1, 1, 3], dtype=torch.int32)
    packed, slots = cache.to(device), ids.to(device)
    out = torch.empty((3, 1, width), dtype=torch.bfloat16, device=device)
    op = _kernel()
    legacy = op(packed, slots).cpu()
    assert torch.isnan(legacy[0]).all()

    op(packed, slots, output=out, zero_invalid_slots=True)
    graph = backend.MUSAGraph()
    with backend.graph(graph):
        op(packed, slots, output=out, zero_invalid_slots=True)

    reference = get_reference("dequantize_dsa_fa3_kv")
    for replay_ids in (ids, torch.tensor([2, -1, 1], dtype=torch.int32)):
        slots.copy_(replay_ids)
        graph.replay()
        expected = reference(cache, replay_ids)
        expected[replay_ids < 0] = 0
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

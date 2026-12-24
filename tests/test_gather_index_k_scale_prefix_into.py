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


from functools import partial
from types import SimpleNamespace

import pytest
import torch

import flaggems_sglang
from baseline.gather_index_k_scale_prefix_into import (
    SHAPES,
    call_golden,
    make_inputs,
)
from flaggems_sglang.ops.gather_index_k_scale_prefix_into import (
    gather_index_k_scale_prefix_into as golden_impl,
)
from flaggems_sglang.reference import get_reference

OP_NAME = "gather_index_k_scale_prefix_into"


def _call_prefix_impl(
    impl, pool, buf, page_indices, seq_len, k_out, scale_out
):
    # GCU caps grid.x at 65535; split long prefixes on page boundaries.
    if flaggems_sglang.vendor_name == "enflame" and seq_len > 65535:
        slots_per_page = pool.slots_per_page
        chunk = (65535 // slots_per_page) * slots_per_page
        for start in range(0, seq_len, chunk):
            end = min(start + chunk, seq_len)
            impl(
                pool,
                buf,
                page_indices[start // slots_per_page :],
                end - start,
                k_out[start:end],
                scale_out[start:end],
            )
        return None
    return call_golden(
        impl, pool, buf, page_indices, seq_len, k_out, scale_out
    )


@pytest.mark.gather_index_k_scale_prefix_into
@pytest.mark.parametrize("shape", SHAPES, ids=[case[0] for case in SHAPES])
@pytest.mark.parametrize("version", ("golden", "v0", "v1", "v2"))
def test_accuracy_gather_index_k_scale_prefix_into(
    shape, version, monkeypatch
):
    args, expected = make_inputs(shape, flaggems_sglang.device)
    if version == "golden":
        op = partial(_call_prefix_impl, golden_impl)
    else:
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        op = flaggems_sglang.get_op(OP_NAME)
    reference_args = (*args[:-2], args[-2].clone(), args[-1].clone())
    assert get_reference(OP_NAME)(*reference_args) is None
    assert op(*args) is None
    for result, reference in zip(args[-2:], reference_args[-2:]):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    for result, ref in zip(args[-2:], expected):
        torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)


@pytest.mark.gather_index_k_scale_prefix_into
@pytest.mark.parametrize("version", ("golden", "v0", "v1", "v2"))
def test_scale_bit_patterns(version, monkeypatch):
    # Signed zero, infinities, a NaN payload and subnormal data are all copied.
    shape = next(case for case in SHAPES if case[0] == "G26")
    args, _ = make_inputs(shape, flaggems_sglang.device)
    pool, buf, page_indices, seq_len, k_out, scale_out = args
    patterns = torch.tensor(
        [0, -2147483648, 2139095040, -8388608, 2143363909, 1],
        dtype=torch.int32,
    )
    scale_count = buf.shape[0] * pool.slots_per_page
    scale_bits = patterns.repeat((scale_count + 5) // 6)[:scale_count]
    scale_bits = scale_bits.reshape(buf.shape[0], pool.slots_per_page)
    buf[:, pool.slots_per_page * 128 :].copy_(
        scale_bits.view(torch.uint8).to(flaggems_sglang.device)
    )
    expected_bits = scale_bits[page_indices.cpu().long()].reshape(-1)[:seq_len]
    before_buf, before_indices = buf.clone(), page_indices.clone()
    monkeypatch.setenv(
        "GET_FLAGGEMS_VERSION", version if version != "golden" else "v0"
    )
    op = (
        partial(call_golden, golden_impl)
        if version == "golden"
        else flaggems_sglang.get_op(OP_NAME)
    )
    op(*args)
    torch.testing.assert_close(
        scale_out[:seq_len].cpu().view(torch.int32),
        expected_bits,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(buf, before_buf, rtol=0, atol=0)
    torch.testing.assert_close(page_indices, before_indices, rtol=0, atol=0)
    torch.testing.assert_close(
        k_out[seq_len:], torch.full_like(k_out[seq_len:], 42), rtol=0, atol=0
    )
    torch.testing.assert_close(
        scale_out[seq_len:],
        torch.full_like(scale_out[seq_len:], -7),
        rtol=0,
        atol=0,
    )


@pytest.mark.gather_index_k_scale_prefix_into
@pytest.mark.parametrize("version", ("golden", "v0", "v1", "v2"))
@pytest.mark.parametrize("aligned", (True, False))
def test_large_pool_int32_page_indices(version, aligned, monkeypatch):
    """int32 page numbers whose byte offset passes 2 GiB must not wrap; the
    aligned output exercises the 32-bit word path, the shifted one the byte
    path."""
    device = flaggems_sglang.device
    slots = 16
    page_bytes = slots * 132
    pages = (2**31) // page_bytes + 64
    chosen = torch.tensor(
        [
            pages - 9,
            pages - 8,
            5,
            pages - 6,
            pages - 5,
            pages - 4,
            pages - 3,
            pages - 2,
            pages - 1,
            pages - 7,
        ]
    )
    keys = torch.randint(
        256,
        (chosen.numel(), slots, 128),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(5),
    )
    scales = (
        torch.arange(chosen.numel() * slots, dtype=torch.float32).reshape(
            chosen.numel(), slots
        )
        / 8
        + 1
    )
    buf = torch.zeros((pages, page_bytes), dtype=torch.uint8, device=device)
    buf[chosen.long()] = torch.cat(
        [
            keys.flatten(1),
            scales.view(torch.uint8).reshape(chosen.numel(), -1),
        ],
        dim=1,
    ).to(device)
    seq_len = chosen.numel() * slots - 3
    page_indices = chosen.to(torch.int32).to(device)
    if aligned:
        k_out = torch.full(
            (seq_len + 3, 128), 42, dtype=torch.uint8, device=device
        )
    else:
        storage = torch.full(
            ((seq_len + 3) * 128 + 1,), 42, dtype=torch.uint8, device=device
        )
        k_out = storage[1:].reshape(seq_len + 3, 128)
    scale_out = torch.full(
        (seq_len + 3,), -7.0, dtype=torch.float32, device=device
    )
    if version == "golden":
        op = partial(call_golden, golden_impl)
    else:
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        op = flaggems_sglang.get_op(OP_NAME)
    op(
        SimpleNamespace(slots_per_page=slots),
        buf,
        page_indices,
        seq_len,
        k_out,
        scale_out,
    )
    torch.get_device_module(device).synchronize()
    torch.testing.assert_close(
        k_out[:seq_len].cpu(), keys.reshape(-1, 128)[:seq_len], rtol=0, atol=0
    )
    torch.testing.assert_close(
        scale_out[:seq_len].cpu(), scales.flatten()[:seq_len], rtol=0, atol=0
    )
    torch.testing.assert_close(
        k_out[seq_len:].cpu(),
        torch.full_like(k_out[seq_len:].cpu(), 42),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        scale_out[seq_len:].cpu(),
        torch.full_like(scale_out[seq_len:].cpu(), -7.0),
        rtol=0,
        atol=0,
    )

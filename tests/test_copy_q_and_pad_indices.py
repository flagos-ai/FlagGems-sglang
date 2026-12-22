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

"""Check query bits, output aliasing and index padding."""

import pytest
import torch

from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.runtime import torch_device_fn

from . import conftest as cfg

OP = "copy_q_and_pad_indices"

pytestmark = pytest.mark.copy_q_and_pad_indices


def _load_ops():
    reference = get_reference(OP)
    return reference, get_candidate(OP, reference=reference)


def _input_storage(shape, strides, offset, dtype, use_extrema=False):
    span = (
        0
        if 0 in shape
        else 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    )
    count = offset + span + 8
    positions = torch.arange(count, dtype=torch.int32)
    if dtype == torch.bfloat16:
        if use_extrema:
            bf16_bits = torch.tensor(
                [
                    0x0000,
                    -0x8000,
                    0x0001,
                    -0x7FFF,
                    0x3F80,
                    -0x4080,
                    0x7F7F,
                    -0x0081,
                    0x7F80,
                    -0x0080,
                    0x7FC0,
                ],
                dtype=torch.int16,
            )
            return bf16_bits[positions % bf16_bits.numel()].view(
                torch.bfloat16
            )
        values = (positions * 15731 + positions // 65536).to(torch.int16)
        special = torch.tensor(
            [32705, -61, 0, -32768, 32640, -128, 1], dtype=torch.int16
        )
        values[offset : offset + special.numel()] = special
        return values.view(torch.bfloat16)
    if use_extrema:
        i32_ext = torch.tensor(
            [-(2**31), -2, -1, 0, 1, 2**31 - 1], dtype=torch.int32
        )
        return i32_ext[positions % i32_ext.numel()]
    values = positions * 12582917 - 104729
    values[offset : offset + 4] = torch.tensor(
        [-2147483648, 2147483647, -1, 0], dtype=dtype
    )
    return values


def _bits(tensor):
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.view(torch.int16)
    return tensor.cpu()


def _verify_strided_case(
    n, h, d, k, p, q_strides, i_stride, q_offset, i_offset, use_extrema=False
):
    ref_op, candidate = _load_ops()
    q_shape = (n, h, d)
    i_shape = (n, k)
    i_strides = (i_stride, 1)
    q_before = _input_storage(
        q_shape, q_strides, q_offset, torch.bfloat16, use_extrema=use_extrema
    )
    i_before = _input_storage(
        i_shape, i_strides, i_offset, torch.int32, use_extrema=use_extrema
    )
    expected_q = _bits(q_before.as_strided(q_shape, q_strides, q_offset))
    expected_i = torch.full((n, p), -1, dtype=torch.int32)
    if n > 0:
        expected_i[:, :k] = i_before.as_strided(i_shape, i_strides, i_offset)

    def run(op):
        q_storage = q_before.to(cfg.device)
        i_storage = i_before.to(cfg.device)
        q = q_storage.as_strided(q_shape, q_strides, q_offset)
        indices = i_storage.as_strided(i_shape, i_strides, i_offset)
        q_was_contiguous = q.is_contiguous()
        q_out, i_out = op(q, indices, p)
        assert q_out.shape == q_shape and q_out.dtype == torch.bfloat16
        assert i_out.shape == (n, p) and i_out.dtype == torch.int32
        assert q_out.device == q.device and i_out.device == indices.device
        assert q_out.is_contiguous() and i_out.is_contiguous()
        if q_was_contiguous:
            assert q_out is q
        else:
            assert q_out.untyped_storage().data_ptr() != q_storage.data_ptr()
        if n:
            assert i_out.untyped_storage().data_ptr() != i_storage.data_ptr()
        assert (tuple(q.shape), q.stride(), q.storage_offset()) == (
            q_shape,
            q_strides,
            q_offset,
        )
        assert (
            tuple(indices.shape),
            indices.stride(),
            indices.storage_offset(),
        ) == (
            i_shape,
            i_strides,
            i_offset,
        )
        assert torch.equal(_bits(q_storage), _bits(q_before))
        assert torch.equal(_bits(i_storage), i_before)
        return _bits(q_out), _bits(i_out)

    reference_q, reference_i = run(ref_op)
    actual_q, actual_i = run(candidate)
    assert torch.equal(reference_q, expected_q)
    assert torch.equal(reference_i, expected_i)
    assert torch.equal(actual_q, reference_q)
    assert torch.equal(actual_i, reference_i)


def _layout_case(name, dims, q_strides, i_stride=None, offsets=(0, 0)):
    if i_stride is None:
        i_stride = dims[3]
    return pytest.param(*dims, q_strides, i_stride, *offsets, id=name)


def _boundary_cases():
    # Cross index tile boundaries with and without a query copy.
    for width in (256, 512, 1024, 2048, 4096, 8192):
        for p in (width - 1, width, width + 1):
            yield _layout_case(
                f"pad-edge-p{p}", (4, 3, 64, p - 1, p), (192, 64, 1)
            )
            yield _layout_case(
                f"fused-edge-p{p}",
                (5, 3, 64, p - 1, p),
                (64, 320, 1),
                p + 2,
                offsets=(0, 1),
            )

    # Shift only the base address while keeping the row pitch aligned.
    for d in (63, 64, 65, 504, 511, 512, 513, 520, 576, 1023, 1024, 1025):
        pitch = (d + 7) // 8 * 8
        for offset in (0, 1):
            yield _layout_case(
                f"q-edge-d{d}-off{offset}",
                (9, 5, d, 2051, 2176),
                (pitch, 9 * pitch, 1),
                2056,
                offsets=(offset, 0),
            )

    # Cover partial row groups and the 8192-element head-major threshold.
    for n in (3, 4, 5, 31, 32, 33):
        for h in (15, 16, 17):
            yield _layout_case(
                f"group-n{n}-h{h}",
                (n, h, 512, 2048, 2112),
                (512, n * 512, 1),
            )

    for layout, strides in (
        ("broadcast-rows", (0, 576, 1)),
        ("broadcast-heads", (576, 0, 1)),
        ("overlap", (40, 16, 1)),
        ("gapped", (7 * 584 + 8, 584, 1)),
    ):
        for stride in (0, 31, 257, 265):
            yield _layout_case(
                f"view-{layout}-istr{stride}",
                (13, 7, 576, 257, 320),
                strides,
                stride,
                offsets=(8, 3),
            )

    # Wide batches exercise the split copy and padding paths.
    for k in (1023, 1024, 1025, 2047, 2048, 2049):
        for layout, strides in (
            ("contig", (64, 32, 1)),
            ("hm", (32, 513 * 32, 1)),
        ):
            yield _layout_case(
                f"split-{layout}-k{k}",
                (513, 2, 32, k, k + 65),
                strides,
                k + 7,
                offsets=(0, 1),
            )

    for n in (65535, 65536, 65537):
        yield _layout_case(f"grid-pad-n{n}", (n, 2, 8, 3, 9), (16, 8, 1))
        yield _layout_case(f"grid-fused-n{n}", (n, 2, 8, 3, 9), (8, n * 8, 1))

    for k in (1, 511, 512, 513, 1023, 1024):
        yield _layout_case(
            f"full-pad-tiles-k{k}", (7, 3, 512, k, 4097), (512, 3584, 1)
        )


def _pad_spec(name, n, k, p, i_stride=None, offsets=(0, 0)):
    return name, (n, 2, 16, k, p), (32, 16), i_stride, offsets


# ID, (N, H, D, K, P), (row stride, head stride), index stride, offsets.
_LAYOUT_SPECS = (
    ("typical-contiguous", (16, 64, 512, 2051, 2112), (32768, 512)),
    ("typical-head-major", (16, 64, 512, 2051, 2112), (512, 8192)),
    ("empty-batch-contig", (0, 3, 4, 2, 4), (12, 4)),
    ("empty-batch-noncontig", (0, 4, 32, 17, 32), (32, 0)),
    ("smallest-nonempty", (1, 1, 1, 1, 2), (1, 1)),
    ("singleton-offset-p511", (1, 3, 17, 510, 511), (17, 17), 517, (3, 5)),
    ("head-row-tails-p512", (3, 3, 512, 511, 512), (512, 1536), 516, (4, 1)),
    (
        "misaligned-head-major-p513",
        (5, 3, 512, 512, 513),
        (512, 2560),
        521,
        (1, 3),
    ),
    (
        "row-head-gaps-multi-tile-pad",
        (3, 3, 171, 1, 1025),
        (532, 176),
        7,
        (5, 3),
    ),
    ("expanded-input-rows", (5, 3, 9, 7, 9), (0, 9), 0, (1, 3)),
    ("core-empty", (0, 4, 512, 31, 64), (2048, 512), 39, (0, 2)),
    ("core-n1-hm", (1, 8, 512, 2051, 2112), (515, 515), 2059, (1, 2)),
    ("core-n3-contig", (3, 64, 512, 2051, 2112), (32768, 512), 2059, (0, 2)),
    ("core-n17-contig", (17, 8, 512, 2051, 2112), (4096, 512), 2059, (0, 2)),
    ("core-n17-hm", (17, 8, 512, 2051, 2112), (515, 8755), 2059, (1, 2)),
    ("core-n42-hm", (42, 64, 512, 2051, 2112), (515, 21630), 2059, (1, 2)),
    ("core-d80-hm", (5, 3, 80, 37, 69), (83, 415), 45, (1, 2)),
    ("core-d513-hm", (13, 2, 513, 129, 520), (516, 6708), 137, (1, 2)),
    ("core-p544-hm", (7, 4, 512, 520, 544), (515, 3605), 528, (1, 2)),
    # Keep Q contiguous to isolate index-copy and padding boundaries.
    _pad_spec("pad-l2-small-edge", 128, 2047, 2048),
    _pad_spec("pad-l2-bypass-aligned", 256, 2048, 2112),
    _pad_spec("pad-l2-bypass-odd-offset", 256, 2047, 2049, 2051, (3, 1)),
    _pad_spec("pad-l2-stream-odd-k", 512, 2051, 2176),
    _pad_spec("pad-l2-stream-large", 1024, 2048, 2112),
    _pad_spec("pad-k127-p128-odd-off", 9, 127, 128, 132, (0, 1)),
    _pad_spec("pad-k2049-p2050", 13, 2049, 2050),
    _pad_spec("pad-wide-tail-k17", 11, 17, 2176),
    _pad_spec("pad-row-bcast-istr0", 17, 2051, 2112, 0),
    _pad_spec("pad-k2048-istr2180-off3", 33, 2048, 2176, 2180, (0, 3)),
    _pad_spec("pad-overlap-istr17", 5, 100, 129, 17, (0, 3)),
    _pad_spec("pad-multiwave-n512", 512, 512, 576),
    _pad_spec("pad-prime-n437", 437, 2051, 2176),
    _pad_spec("dma-n400-k2048-aligned", 400, 2048, 2112),
    _pad_spec("dma-n401-k2048-p2049", 401, 2048, 2049),
    _pad_spec("dma-n403-k2048-unaligned", 403, 2048, 2179, 2051, (0, 3)),
    _pad_spec("dma-n405-k4096-multichunk", 405, 4096, 4227, 4100, (0, 1)),
    _pad_spec("dma-n402-k2048-overlap", 402, 2048, 2112, 13, (0, 2)),
    _pad_spec("dma-n402-k4096-overlap", 402, 4096, 4224, 13, (0, 2)),
    _pad_spec("dma-n400-k2048-istr0", 400, 2048, 2112, 0, (0, 5)),
    _pad_spec("dma-n45-k13-p19", 45, 13, 19),
    _pad_spec("dma-n45-k16-p19", 45, 16, 19),
    _pad_spec("dma-n45-k13-p24-off1", 45, 13, 24, 21, (0, 1)),
    _pad_spec("dma-huge-istride-70000", 6, 16, 24, 70000),
    _pad_spec("wide-pu-16376-exact", 3, 16370, 16376),
    _pad_spec("wide-pu-16384-cross", 3, 16375, 16377),
    _pad_spec("wide-p-16384", 3, 16380, 16384),
    _pad_spec("wide-p-20000", 3, 17003, 20000),
    # Wide rows, irregular strides, broadcasts and overlapping views.
    ("wide-fused-p16500", (4, 4, 64, 16380, 16500), (64, 260), 16385, (1, 1)),
    (
        "wide-fused-d576-p18000",
        (2, 8, 576, 17003, 18000),
        (576, 1156),
        17003,
        (1, 0),
    ),
    ("multibatch-n64-p1031", (64, 2, 16, 1024, 1031), (32, 16)),
    ("multibatch-n200-p3077", (200, 2, 16, 3000, 3077), (32, 16)),
    ("fused-aligned-h1-d8", (5, 1, 8, 31, 64), (16, 8)),
    ("fused-aligned-d504", (7, 5, 504, 513, 1024), (4032, 512)),
    ("fused-aligned-d520", (9, 4, 520, 1023, 1024), (2112, 528)),
    ("fused-aligned-d576-hm", (32, 16, 576, 2048, 2112), (576, 18432)),
    ("fused-d576-large-hm", (32, 32, 576, 128, 192), (576, 18432)),
    ("fused-d576-flat-strided", (16, 32, 576, 256, 320), (18560, 580)),
    (
        "fused-d576-small-hm-off1",
        (16, 4, 576, 65, 96),
        (576, 9232),
        65,
        (1, 0),
    ),
    ("fused-aligned-d768", (9, 4, 768, 512, 576), (3104, 776)),
    ("fused-d768-hm", (8, 4, 768, 64, 96), (768, 6144)),
    ("fused-aligned-d1024", (5, 3, 1024, 1025, 2048), (3096, 1032)),
    ("fused-d1536-hm", (4, 3, 1536, 31, 64), (1536, 6144)),
    ("fused-aligned-d1544-multitile", (5, 3, 1544, 33, 64), (4656, 1552)),
    ("fused-d2048-multichunk", (3, 2, 2048, 129, 192), (4112, 2056)),
    ("fused-aligned-d2056-multitile", (4, 3, 2056, 33, 64), (6192, 2064)),
    ("fused-n1-strided-heads", (1, 8, 576, 33, 64), (0, 600)),
    ("fused-h1-strided-rows-s1-0", (8, 1, 576, 33, 64), (600, 0)),
    ("fused-odd-d1-hm", (4, 3, 1, 5, 8), (1, 4)),
    ("fused-odd-d7-hm", (6, 5, 7, 13, 16), (7, 42), 13, (1, 0)),
    ("fused-unaligned-d7", (5, 3, 7, 3, 5), (30, 9), 3, (1, 1)),
    ("fused-unaligned-d33", (5, 3, 33, 257, 320), (120, 37), 260, (3, 2)),
    (
        "fused-unaligned-d129-padded",
        (9, 7, 129, 127, 128),
        (924, 132),
        127,
        (1, 0),
    ),
    (
        "fused-unaligned-d129",
        (5, 3, 129, 1023, 1025),
        (420, 133),
        1023,
        (1, 0),
    ),
    ("fused-strided-heads-d512", (23, 9, 512, 511, 512), (9216, 1024)),
    ("fused-odd-d513-hm", (21, 5, 513, 2049, 2050), (513, 10773)),
    (
        "fused-unaligned-d513",
        (5, 3, 513, 2051, 2176),
        (1600, 520),
        2055,
        (1, 3),
    ),
    ("fused-d128-padded-off3", (4, 8, 128, 64, 128), (1040, 130), 64, (3, 0)),
    (
        "fused-unaligned-d1025-smallp",
        (5, 4, 1025, 17, 32),
        (4120, 1030),
        17,
        (1, 0),
    ),
    (
        "fused-unaligned-d1025",
        (4, 3, 1025, 4095, 4100),
        (3200, 1030),
        4095,
        (1, 1),
    ),
    ("fused-unaligned-d1537", (4, 3, 1537, 65, 128), (4700, 1544), 65, (3, 1)),
    ("broadcast-n-zero-stride", (9, 8, 512, 257, 320), (0, 512)),
    ("broadcast-h-zero-stride", (7, 6, 64, 33, 64), (64, 0)),
    ("broadcast-h-zero-large-hd", (16, 32, 512, 65, 128), (512, 0)),
    ("broadcast-nh-zero-odd-d19", (5, 4, 19, 16, 24), (0, 0), 16, (1, 0)),
    ("broadcast-all-zero-stride", (7, 5, 64, 33, 64), (0, 0), 0),
    (
        "broadcast-nh-zero-multiwave",
        (64, 32, 576, 257, 320),
        (0, 0),
        257,
        (3, 0),
    ),
    ("overlapping-aligned-strides", (6, 5, 64, 513, 1027), (16, 8), 128),
    ("overlapping-small-d64", (6, 5, 64, 31, 64), (7, 3), 31, (1, 0)),
    (
        "overlapping-unaligned-strides",
        (6, 5, 73, 513, 1027),
        (19, 11),
        127,
        (2, 3),
    ),
    ("overlapping-d576", (5, 4, 576, 65, 96), (19, 11), 65, (2, 0)),
    ("overlapping-d1536", (5, 4, 1536, 65, 96), (19, 11), 65, (2, 0)),
)


def _fixed_cases():
    for name, dims, strides, *options in _LAYOUT_SPECS:
        yield _layout_case(name, dims, (*strides, 1), *options)


@pytest.mark.parametrize(
    "n,h,d,k,p,q_strides,i_stride,q_offset,i_offset",
    [*_fixed_cases(), *_boundary_cases()],
)
def test_copy_q_and_pad_indices(
    n, h, d, k, p, q_strides, i_stride, q_offset, i_offset
):
    _verify_strided_case(
        n, h, d, k, p, q_strides, i_stride, q_offset, i_offset
    )


@pytest.mark.parametrize(
    "n,h,d,k,p,q_strides,q_offset",
    [
        pytest.param(
            11, 5, 33, 67, 128, (5 * 33, 33, 1), 0, id="extrema-contig"
        ),
        pytest.param(11, 5, 33, 67, 128, (33, 11 * 33, 1), 0, id="extrema-hm"),
        pytest.param(
            12, 6, 576, 127, 131, (576, 12 * 576, 1), 0, id="extrema-d576-hm"
        ),
        pytest.param(9, 7, 576, 65, 73, (0, 0, 1), 1, id="extrema-d576-bcast"),
    ],
)
def test_copy_q_bitwise_extrema_and_signed_zero(
    n, h, d, k, p, q_strides, q_offset
):
    _verify_strided_case(
        n, h, d, k, p, q_strides, k, q_offset, 0, use_extrema=True
    )


@pytest.mark.parametrize("contiguous_q", [True, False])
def test_copy_q_large_n_over_65535_grid_swap(contiguous_q):
    n, h, d, k, p = 70000, 1, 8, 3, 8
    _, candidate = _load_ops()
    dev = cfg.device
    base = torch.randn(
        (n, h, d if contiguous_q else d + 8), dtype=torch.bfloat16, device=dev
    )
    q = base if contiguous_q else base[:, :, :d]
    indices = torch.randint(-1000, 1000, (n, k), dtype=torch.int32, device=dev)
    q_out, i_out = candidate(q, indices, p)
    assert (q_out is q) == contiguous_q
    assert torch.equal(_bits(q_out), _bits(q.contiguous()))
    assert torch.equal(i_out[:, :k], indices)
    assert (i_out[:, k:] == -1).all()


@pytest.mark.parametrize("contiguous_q", [True, False])
def test_copy_q_large_n_wide_p_grid_safety(contiguous_q):
    _, candidate = _load_ops()
    dev = cfg.device
    n, h, d, k, p = 8200, (1 if contiguous_q else 2), 16, 16380, 16384
    if contiguous_q:
        q = torch.empty((n, h, d), dtype=torch.bfloat16, device=dev)
    else:
        q = (
            _input_storage((n, h, d), (0, d, 1), 0, torch.bfloat16)
            .to(dev)
            .as_strided(
                (n, h, d),
                (0, d, 1),
                0,
            )
        )
    indices = torch.arange(k, dtype=torch.int32, device=dev).as_strided(
        (n, k), (0, 1), 0
    )
    q_out, i_out = candidate(q, indices, p)
    assert (q_out is q) == contiguous_q
    assert q_out.is_contiguous() and q_out.shape == (n, h, d)
    assert i_out.shape == (n, p)
    ref_i0 = torch.full((p,), -1, dtype=torch.int32)
    ref_i0[:k].copy_(indices[0].cpu())
    assert torch.equal(i_out[0].cpu(), ref_i0)
    assert torch.equal(i_out[n // 2].cpu(), ref_i0)
    assert torch.equal(i_out[-1].cpu(), ref_i0)
    if not contiguous_q:
        ref_q0 = _bits(q[0].contiguous())
        assert torch.equal(_bits(q_out[0]), ref_q0)
        assert torch.equal(_bits(q_out[-1]), ref_q0)


def test_copy_q_large_h_over_65535():
    n, h, d, k, p = 1, 70000, 8, 5, 16
    _, candidate = _load_ops()
    dev = cfg.device
    q = torch.randn((n, h, d + 8), dtype=torch.bfloat16, device=dev)[:, :, :d]
    indices = torch.randint(-100, 100, (n, k), dtype=torch.int32, device=dev)
    q_out, i_out = candidate(q, indices, p)
    assert q_out is not q and q_out.is_contiguous()
    assert torch.equal(_bits(q_out), _bits(q.contiguous()))
    assert torch.equal(i_out[:, :k], indices)
    assert (i_out[:, k:] == -1).all()


def test_copy_q_shared_storage_isolation_and_singleton_aliasing():
    _, candidate = _load_ops()
    dev = cfg.device
    raw = torch.randint(-10000, 10000, (8192,), dtype=torch.int32, device=dev)
    q_nc = raw.view(torch.bfloat16)[: 2 * 4 * 72].view(2, 4, 72)[:, :, :64]
    idx = raw[: 2 * 100].view(2, 100)
    q_snap = _bits(q_nc.contiguous()).clone()
    i_snap = idx.cpu().clone()
    q_out, i_out = candidate(q_nc, idx, 128)
    assert q_out is not q_nc and i_out is not idx
    assert torch.equal(_bits(q_out), q_snap)
    assert torch.equal(i_out[:, :100].cpu(), i_snap)
    assert (i_out[:, 100:] == -1).all()
    q_out.fill_(0)
    i_out.fill_(999)
    assert torch.equal(_bits(q_nc.contiguous()), q_snap)
    assert torch.equal(idx.cpu(), i_snap)

    # Strides on singleton axes do not affect contiguity.
    q_n1 = torch.randn(
        (1, 4, 64), dtype=torch.bfloat16, device=dev
    ).as_strided(
        (1, 4, 64),
        (999, 64, 1),
        0,
    )
    q_h1 = torch.randn(
        (4, 1, 64), dtype=torch.bfloat16, device=dev
    ).as_strided(
        (4, 1, 64),
        (64, 999, 1),
        0,
    )
    assert q_n1.is_contiguous() and q_h1.is_contiguous()
    for qt in (q_n1, q_h1):
        ix = torch.randint(
            -50, 50, (qt.shape[0], 17), dtype=torch.int32, device=dev
        )
        qo, io = candidate(qt, ix, 32)
        assert (
            qo is qt
            and torch.equal(io[:, :17], ix)
            and (io[:, 17:] == -1).all()
        )


def test_copy_q_non_default_stream():
    _, candidate = _load_ops()
    dev = cfg.device
    stream = torch_device_fn.Stream(device=dev)
    q_nc = torch.randn((19, 8, 72), dtype=torch.bfloat16, device=dev)[
        :, :, :64
    ]
    idx_nc = torch.randint(
        -500, 500, (19, 1025), dtype=torch.int32, device=dev
    )
    q_c = torch.randn((404, 2, 16), dtype=torch.bfloat16, device=dev)
    idx_c = torch.randint(
        -500, 500, (404, 2048), dtype=torch.int32, device=dev
    )
    stream.wait_stream(torch_device_fn.current_stream(dev))
    with torch_device_fn.stream(stream):
        q_out_nc, i_out_nc = candidate(q_nc, idx_nc, 2052)
        q_out_c, i_out_c = candidate(q_c, idx_c, 2112)
    stream.synchronize()
    assert q_out_nc is not q_nc and torch.equal(
        _bits(q_out_nc), _bits(q_nc.contiguous())
    )
    assert (
        torch.equal(i_out_nc[:, :1025], idx_nc)
        and (i_out_nc[:, 1025:] == -1).all()
    )
    assert q_out_c is q_c
    assert (
        torch.equal(i_out_c[:, :2048], idx_c)
        and (i_out_c[:, 2048:] == -1).all()
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "q_dtype_fp32",
        "q_dtype_fp16",
        "indices_dtype",
        "q_rank",
        "indices_rank",
        "q_inner_stride",
        "indices_inner_stride",
        "batch_mismatch",
        "empty_heads",
        "empty_head_dim",
        "empty_indices_width",
        "equal_width",
        "smaller_width",
        "cpu_q",
        "cpu_indices",
        "cpu_both",
    ],
)
def test_copy_q_and_pad_indices_rejects_invalid(invalid):
    ref_op, candidate = _load_ops()
    q = torch.zeros((2, 3, 8), dtype=torch.bfloat16, device=cfg.device)
    indices = torch.zeros((2, 4), dtype=torch.int32, device=cfg.device)
    p = 8
    if invalid == "q_dtype_fp32":
        q = q.float()
    elif invalid == "q_dtype_fp16":
        q = q.half()
    elif invalid == "indices_dtype":
        indices = indices.long()
    elif invalid == "q_rank":
        q = q[:, 0]
    elif invalid == "indices_rank":
        indices = indices.unsqueeze(1)
    elif invalid == "q_inner_stride":
        q = q[..., ::2]
    elif invalid == "indices_inner_stride":
        indices = indices[:, ::2]
    elif invalid == "batch_mismatch":
        indices = indices[:1]
    elif invalid == "empty_heads":
        q = q[:, :0]
    elif invalid == "empty_head_dim":
        q = q[..., :0]
    elif invalid == "empty_indices_width":
        indices = indices[:, :0]
    elif invalid == "equal_width":
        p = indices.shape[1]
    elif invalid == "smaller_width":
        p = indices.shape[1] - 1
    elif invalid == "cpu_q":
        q = q.cpu()
    elif invalid == "cpu_indices":
        indices = indices.cpu()
    elif invalid == "cpu_both":
        q, indices = q.cpu(), indices.cpu()
    for op in (ref_op, candidate):
        with pytest.raises(ValueError):
            op(q, indices, p)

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

"""Correctness tests for the multi-decode KPool write plan."""

import pytest
import torch

from benchmark.test_update_kpool_write_plan_cuda_graph_multi_decode import (
    CORE_CASES,
    build_write_starts,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate

from . import conftest as cfg

OP_NAME = "update_kpool_write_plan_cuda_graph_multi_decode"

_BENCH_CASES = [(*row, torch.int64, torch.int32, 1) for row in CORE_CASES]


def _edge(
    name,
    shape,
    pattern="mixed_agentic",
    *,
    req_dtype=torch.int32,
    page_dtype=torch.int32,
    page_offset=1,
):
    return (name, *shape, pattern, req_dtype, page_dtype, page_offset)


# Shape: batch, plans, pool size, slots per page, max context, row padding.
_EDGE_CASES = [
    _edge("edge_empty_bs0_3p", (0, 3, 4, 16, 64, 0), "uniform_edge"),
    _edge("edge_empty_bs0_4p", (0, 4, 4, 16, 64, 0), "uniform_edge"),
    _edge("edge_zero_write_start_4p", (8, 4, 4, 16, 1, 0), "uniform_edge"),
    _edge("edge_pool1_slots16_3p", (8, 3, 1, 16, 1024, 0)),
    _edge("edge_pool16_slots1_4p", (9, 4, 16, 1, 1024, 3)),
    _edge("edge_pool16_slots16_4p", (16, 4, 16, 16, 32768, 0)),
    _edge("edge_prime_pool3_slots7_4p", (19, 4, 3, 7, 4096, 5)),
    _edge(
        "edge_prime_pool5_slots11_3p", (23, 3, 5, 11, 8192, 7), page_offset=13
    ),
    _edge(
        "edge_comp_pool6_slots10_4p",
        (29, 4, 6, 10, 16384, 9),
        "coding_swebench",
        page_offset=5,
    ),
    _edge(
        "edge_comp_pool9_slots14_3p",
        (31, 3, 9, 14, 16384, 1),
        "reason_1k8k",
        page_offset=9,
    ),
    _edge(
        "edge_prime_pool13_slots17_4p",
        (43, 4, 13, 17, 32768, 11),
        "long_128k",
        req_dtype=torch.int64,
        page_offset=21,
    ),
    _edge("edge_odd_bs7_strided_3p", (7, 3, 4, 16, 8192, 19)),
    _edge(
        "edge_int64_req_indices_4p",
        (32, 4, 4, 16, 16384, 0),
        "reason_1k8k",
        req_dtype=torch.int64,
    ),
    _edge(
        "edge_int64_page_table_3p",
        (32, 3, 4, 32, 32768, 7),
        page_dtype=torch.int64,
        page_offset=1 << 20,
    ),
    _edge(
        "edge_high_page_id_64bit_4p",
        (16, 4, 4, 64, 16384, 0),
        "reason_1k8k",
        page_offset=100_000_000,
    ),
    _edge(
        "edge_40bit_page_id_4p",
        (17, 4, 4, 32, 16384, 3),
        "reason_1k8k",
        req_dtype=torch.int64,
        page_dtype=torch.int64,
        page_offset=1 << 40,
    ),
    _edge("bound_bs1_nonpow2_4p", (1, 4, 5, 13, 4096, 3), page_offset=7),
    _edge("bound_bs2_3p", (2, 3, 4, 16, 4096, 0), "chat_1k1k"),
    _edge("bound_bs3_4p", (3, 4, 3, 7, 4096, 1), "chat_1k1k"),
    _edge("bound_bs5_3p", (5, 3, 4, 16, 8192, 2), "reason_1k8k"),
    _edge("bound_blk8_m1_bs7_4p", (7, 4, 4, 16, 8192, 0)),
    _edge("bound_blk8_p1_bs9_3p", (9, 3, 4, 16, 8192, 0)),
    _edge("bound_blk16_m1_bs15_4p", (15, 4, 4, 16, 16384, 0)),
    _edge("bound_blk16_p1_bs17_3p", (17, 3, 4, 16, 16384, 0)),
    _edge("bound_blk32_m1_bs31_4p", (31, 4, 4, 16, 16384, 0)),
    _edge("bound_blk32_eq_bs32_4p", (32, 4, 4, 16, 16384, 0)),
    _edge("bound_blk32_p1_bs33_3p", (33, 3, 4, 16, 16384, 0)),
    _edge("bound_core40_m1_bs39_4p", (39, 4, 4, 16, 16384, 0)),
    _edge("bound_core40_eq_bs40_3p", (40, 3, 4, 16, 16384, 0)),
    _edge("bound_core40_p1_bs41_4p", (41, 4, 4, 16, 16384, 0)),
    _edge("bound_blk64_m1_bs63_3p", (63, 3, 4, 16, 16384, 1)),
    _edge("bound_blk64_p1_bs65_4p", (65, 4, 4, 16, 16384, 1)),
    _edge("bound_core80_m1_bs79_3p", (79, 3, 3, 7, 16384, 2)),
    _edge("bound_core80_eq_bs80_4p", (80, 4, 4, 16, 16384, 0)),
    _edge("bound_core80_p1_bs81_3p", (81, 3, 4, 16, 16384, 0)),
    _edge("bound_wave320_m1_bs319_4p", (319, 4, 4, 16, 16384, 0), "chat_1k1k"),
    _edge("bound_wave320_eq_bs320_3p", (320, 3, 4, 16, 16384, 0), "chat_1k1k"),
    _edge("bound_wave320_p1_bs321_4p", (321, 4, 4, 16, 16384, 0), "chat_1k1k"),
    _edge(
        "bound_wave1280_m1_bs1279_4p", (1279, 4, 4, 16, 8192, 0), "chat_1k1k"
    ),
    _edge(
        "bound_wave1280_eq_bs1280_3p", (1280, 3, 4, 16, 8192, 0), "chat_1k1k"
    ),
    _edge(
        "bound_wave1280_p1_bs1281_4p", (1281, 4, 4, 16, 8192, 0), "chat_1k1k"
    ),
    _edge(
        "bound_cap2560_m1_bs2559_3p", (2559, 3, 4, 16, 4096, 0), "chat_1k1k"
    ),
    _edge("bound_cap2560_p1_bs2561_4p", (2561, 4, 3, 7, 4096, 3), "chat_1k1k"),
    _edge("bound_div1_pool1_slots1_4p", (35, 4, 1, 1, 256, 0)),
    _edge(
        "bound_gt256_prime_257_263_4p",
        (37, 4, 257, 263, 524288, 5),
        "long_256k",
        req_dtype=torch.int64,
        page_dtype=torch.int64,
        page_offset=1 << 33,
    ),
    _edge(
        "bound_gt500_prime_509_521_3p",
        (45, 3, 509, 521, 1048576, 3),
        "ultra_1m",
        req_dtype=torch.int64,
        page_dtype=torch.int64,
        page_offset=1 << 34,
    ),
]

ALL_CASES = _BENCH_CASES + _EDGE_CASES


def _get_ops():
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    return reference, candidate


def _make_outputs(bs, plans, device, *, req_dtype=torch.int32, fill=None):
    def allocate(dtype):
        if fill is None:
            return torch.empty(bs, dtype=dtype, device=device)
        if fill == 0:
            return torch.zeros(bs, dtype=dtype, device=device)
        return torch.full((bs,), fill, dtype=dtype, device=device)

    dtypes = (req_dtype, torch.int32, torch.int32, torch.int64)
    return [allocate(dtype) for _ in range(plans) for dtype in dtypes]


def _make_inputs(
    bs,
    plan_count,
    pool_size,
    slots_per_page,
    max_ctx,
    stride_pad=0,
    pattern="mixed_agentic",
    req_dtype=torch.int32,
    page_dtype=torch.int32,
    page_offset=1,
):
    device = cfg.device
    page_tokens = pool_size * slots_per_page
    num_pages = max(1, max_ctx // page_tokens + 2)
    stride_cols = num_pages + stride_pad
    rows = torch.arange(bs, device=device, dtype=torch.int64)
    cols = torch.arange(stride_cols, device=device, dtype=torch.int64)
    pages_full = (
        (cols[None, :] * max(bs, 1) + rows[:, None] + page_offset)
        .to(page_dtype)
        .contiguous()
    )
    pages = pages_full[:, :num_pages]
    starts = build_write_starts(
        bs, max_ctx, pool_size, slots_per_page, pattern, torch.int32, device
    )
    requests = (bs - 1 - rows).to(req_dtype)

    def alloc_outs(dev):
        return _make_outputs(bs, plan_count, dev, req_dtype=req_dtype, fill=-7)

    return starts, requests, pages, alloc_outs


def _assert_matches_ref(
    starts,
    requests,
    pages,
    cand_outs,
    pool_size,
    slots,
    force_cpu_ref=False,
):
    reference, candidate = _get_ops()
    ref_dev = (
        torch.device("cpu") if (cfg.TO_CPU or force_cpu_ref) else cfg.device
    )
    ref_outs = [
        torch.full((t.shape[0],), -7, dtype=t.dtype, device=ref_dev)
        for t in cand_outs
    ]
    reference(
        starts.to(ref_dev).clone(),
        requests.to(ref_dev).clone(),
        pages.to(ref_dev).clone(),
        *ref_outs,
        pool_size=pool_size,
        slots_per_page=slots,
    )
    ret = candidate(
        starts,
        requests,
        pages,
        *cand_outs,
        pool_size=pool_size,
        slots_per_page=slots,
    )
    assert ret is None
    for actual, expected in zip(cand_outs, ref_outs):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.cpu(), expected.cpu())


@pytest.mark.parametrize("case", ALL_CASES, ids=[c[0] for c in ALL_CASES])
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_update_kpool_write_plan_cuda_graph_multi_decode(case):
    pool, slots = case[3:5]
    starts, requests, pages, alloc_outs = _make_inputs(*case[1:])
    _assert_matches_ref(
        starts, requests, pages, alloc_outs(cfg.device), pool, slots
    )


_DTYPE_COMBOS = [
    (ws_dt, rq_dt, pt_dt, plans, ps, sp)
    for (ps, sp) in ((4, 16), (3, 7))
    for ws_dt in (torch.int32, torch.int64)
    for rq_dt in (torch.int32, torch.int64)
    for pt_dt in (torch.int32, torch.int64)
    for plans in (3, 4)
]


@pytest.mark.parametrize("combo", _DTYPE_COMBOS)
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_all_input_and_heterogeneous_output_dtypes(combo):
    ws_dt, rq_dt, pt_dt, plans, pool_size, slots = combo
    bs, dev = 35, cfg.device
    ws = torch.arange(bs, device=dev, dtype=ws_dt) * 11
    rq = (torch.arange(bs, device=dev, dtype=rq_dt) * 3) + 5
    hi_off = (1 << 33) if pt_dt == torch.int64 else 50000
    pt = torch.arange(bs * 32, device=dev, dtype=pt_dt).reshape(bs, 32)
    pt = pt + hi_off
    outs = []
    for p_idx in range(plans):
        r_dt = torch.int64 if (p_idx % 2 == 1) else rq_dt
        w_dt = torch.int64 if (p_idx == 2) else torch.int32
        t_dt = torch.int64 if (p_idx == 1) else torch.int32
        outs.extend(
            torch.full((bs,), -9, dtype=dt, device=dev)
            for dt in (r_dt, w_dt, t_dt, torch.int64)
        )
    _assert_matches_ref(ws, rq, pt, outs, pool_size, slots, force_cpu_ref=True)


# Golden addresses vectors at +b and page columns at +group. Exercise only
# row pitch, storage offsets and contiguous guarded output slices on device.
@pytest.mark.parametrize(
    "bs,plans,pitch,off",
    [
        pytest.param(37, 4, 0, 0, id="broadcast_2d_row"),
        pytest.param(37, 4, 3, 0, id="overlap_2d_row_stride"),
        pytest.param(37, 3, 35, 1, id="unaligned_odd_offset_1_3p"),
        pytest.param(37, 4, 35, 3, id="unaligned_odd_offset_3_4p"),
        pytest.param(32, 4, 35, 3, id="unaligned_odd_offset_3_bs32"),
        pytest.param(19, 4, 35, 5, id="unaligned_odd_offset_5_bs19"),
        pytest.param(65, 4, 35, 7, id="unaligned_odd_offset_7_bs65"),
        pytest.param(6, 4, 70000, 0, id="huge_stride0_70000"),
        pytest.param(6, 4, 131072, 0, id="huge_stride0_131072"),
        (63, 3, 0, 1),
        (65, 4, 0, 3),
        (64, 3, 1, 2),
        (129, 4, 19, 5),
        (1, 3, 20, 7),
        (64, 4, 20, 9),
        (127, 3, 21, 11),
        (128, 4, 31, 4),
        (129, 3, 64, 15),
        (257, 4, 257, 3),
        (65, 3, 1024, 7),
        (33, 4, 2048, 1),
    ],
)
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_extreme_layouts_and_strides(bs, plans, pitch, off):
    dev = cfg.device
    pool_size, slots, cols = 4, 16, 20
    n = off + bs + 64
    ws_buf = (torch.arange(n, device=dev, dtype=torch.int32) * 83) % (
        cols * 64
    )
    rq_buf = torch.arange(n, device=dev, dtype=torch.int32) + 10
    ws = ws_buf[off : off + bs]
    rq = rq_buf[off : off + bs]
    ws[-1] = cols * 64 - 1
    # The table may share read-only rows. Its last element is in bounds.
    raw = (
        torch.arange(
            off + (bs - 1) * pitch + cols, device=dev, dtype=torch.int32
        )
        + 77
    )
    pt = torch.as_strided(raw, (bs, cols), (pitch, 1), storage_offset=off)
    assert pt.stride() == (pitch, 1)
    pad_buffers = _make_outputs(n, plans, dev, fill=-3)
    outs = [buf[off : off + bs] for buf in pad_buffers]
    before = [v.clone() for v in (ws_buf, rq_buf, raw)]
    _assert_matches_ref(ws, rq, pt, outs, pool_size, slots, force_cpu_ref=True)
    for v, expected in zip((ws_buf, rq_buf, raw), before):
        assert torch.equal(v, expected)
    for buf in pad_buffers:
        assert torch.all(buf[:off] == -3)
        assert torch.all(buf[off + bs :] == -3)


@pytest.mark.parametrize("mask", list(range(1, 15)))
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_partial_fourth_plan_matches_reference(mask):
    reference, candidate = _get_ops()
    dev = cfg.device
    t32 = torch.zeros(4, dtype=torch.int32, device=dev)
    t64 = torch.zeros(4, dtype=torch.int64, device=dev)
    pt = torch.zeros((4, 8), dtype=torch.int32, device=dev)
    templates = (t32, t32, t32, t64)
    base_outs = [t.clone() for t in templates * 3]
    opt3 = [
        t.clone() if mask & (1 << i) else None for i, t in enumerate(templates)
    ]
    # Golden compares presence of req_out3 with the conjunction of the
    # other three pointers. With no request output, a partial trio is ignored.
    kwargs = dict(pool_size=4, slots_per_page=16)
    ws = torch.tensor([0, 63, 64, 129], dtype=torch.int32, device=dev)
    rq = torch.arange(4, dtype=torch.int32, device=dev) + 11
    ref_outs = [torch.full_like(t, -2) for t in base_outs]
    for t in opt3:
        if t is not None:
            t.fill_(-37)
    if bool(mask & 1) != ((mask & 14) == 14):
        for op in (reference, candidate):
            with pytest.raises(
                AssertionError, match="fourth decode plan outputs"
            ):
                op(ws, rq, pt, *base_outs, *opt3, **kwargs)
        for t in base_outs:
            assert torch.all(t == 0)
    else:
        reference(ws, rq, pt, *ref_outs, *opt3, **kwargs)
        assert candidate(ws, rq, pt, *base_outs, *opt3, **kwargs) is None
        for actual, expected in zip(base_outs, ref_outs):
            assert torch.equal(actual, expected)
    for t in opt3:
        if t is not None:
            assert torch.all(t == -37)


@pytest.mark.parametrize(
    "alias_target", ["req_ws", "ws_ws", "tail_ws", "req_rq"]
)
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_inplace_input_output_aliasing(alias_target):
    reference, candidate = _get_ops()
    dev = torch.device(cfg.device)
    bs = 67
    ws = (torch.arange(bs, device=dev, dtype=torch.int32) * 23) + 5
    rq = torch.arange(bs, device=dev, dtype=torch.int32) + 100
    pt = torch.arange(bs * 32, device=dev, dtype=torch.int32).reshape(bs, 32)
    ws_ref, rq_ref = ws.cpu().clone(), rq.cpu().clone()

    outs = _make_outputs(bs, 3, dev)
    if alias_target == "req_ws":
        outs[0] = ws
    elif alias_target == "ws_ws":
        outs[1] = ws
    elif alias_target == "tail_ws":
        outs[2] = ws
    elif alias_target == "req_rq":
        outs[0] = rq

    ref_outs = _make_outputs(bs, 3, device=None)
    reference(
        ws_ref, rq_ref, pt.cpu(), *ref_outs, pool_size=4, slots_per_page=16
    )
    candidate(ws, rq, pt, *outs, pool_size=4, slots_per_page=16)
    for a, b in zip(outs, ref_outs):
        assert torch.equal(a.cpu(), b)


@pytest.mark.parametrize(
    "ws_val",
    [0, 1, 256, 257, 257 * 263 - 1, 257 * 263, (1 << 31) - 1],
)
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_int32_extremes_and_dcache_coherence(ws_val):
    _, candidate = _get_ops()
    dev = cfg.device
    ws = torch.tensor(
        [0, ws_val, (1 << 31) - 1], dtype=torch.int32, device=dev
    )
    rq = torch.tensor([7, 8, 9], dtype=torch.int32, device=dev)
    pt = torch.full((3, 31775), 11, dtype=torch.int64, device=dev)
    outs = _make_outputs(3, 3, dev, fill=0)
    candidate(ws, rq, pt, *outs, pool_size=257, slots_per_page=263)
    pg_mid = (ws_val // 257) // 263
    pt[1, pg_mid] = (1 << 35) + 19
    pt[2, 31771] = (1 << 35) + 13
    candidate(ws, rq, pt, *outs, pool_size=257, slots_per_page=263)
    bp_mid = ws_val // 257
    assert int(outs[2][1].item()) == bp_mid * 257
    assert int(outs[3][1].item()) == ((1 << 35) + 19) * 263 + (bp_mid % 263)
    bp_max = ((1 << 31) - 1) // 257
    assert int(outs[3][2].item()) == ((1 << 35) + 13) * 263 + (bp_max % 263)


@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_coredim_gt_65535_and_non_default_stream():
    _, candidate = _get_ops()
    dev = cfg.device
    bs_big = 64 * 65536 + 9
    ws = torch.zeros(bs_big, dtype=torch.int32, device=dev)
    ws[-1] = 4 * 16 * 2 + 4 * 5 + 1
    rq = torch.arange(bs_big, dtype=torch.int32, device=dev)
    row_pages = torch.tensor([10, 20, 30, 40], dtype=torch.int32, device=dev)
    pt = torch.as_strided(row_pages, size=(bs_big, 4), stride=(0, 1))
    outs = _make_outputs(bs_big, 3, dev)
    is_npu = hasattr(torch, "npu") and str(dev).startswith("npu")
    stream_mod = torch.npu if is_npu else torch.cuda
    st = stream_mod.Stream()
    st.wait_stream(stream_mod.current_stream())
    with stream_mod.stream(st):
        candidate(ws, rq, pt, *outs, pool_size=4, slots_per_page=16)
    st.synchronize()
    assert int(outs[0][-1].item()) == bs_big - 1
    assert int(outs[3][-1].item()) == 30 * 16 + 5


@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_inplace_mutation_replay():
    dev = cfg.device
    bs = 29
    ws = torch.zeros(bs, dtype=torch.int32, device=dev)
    rq = torch.zeros(bs, dtype=torch.int32, device=dev)
    pt = torch.ones((bs, 24), dtype=torch.int32, device=dev)
    outs = _make_outputs(bs, 4, dev, fill=0)
    for step in (1, 2, 3):
        ws.copy_((torch.arange(bs, device=dev, dtype=torch.int32) * 17) + step)
        rq.copy_(torch.arange(bs, device=dev, dtype=torch.int32) + step * 50)
        pt.copy_(
            torch.arange(bs * 24, device=dev, dtype=torch.int32).reshape(
                bs, 24
            )
            + step * 1000
        )
        _assert_matches_ref(
            ws, rq, pt, outs, pool_size=4, slots=16, force_cpu_ref=True
        )


@pytest.mark.parametrize(
    "bs,plans,pool,slots",
    [
        (1, 3, 1, 1),
        (7, 4, 3, 7),
        (32, 3, 4, 12),
        (63, 4, 4, 16),
        (64, 3, 4, 16),
        (65, 4, 4, 16),
        (127, 3, 5, 11),
        (128, 4, 8, 8),
        (129, 3, 257, 263),
    ],
)
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_int64_request_and_page_bits(bs, plans, pool, slots):
    dev = cfg.device
    rows = torch.arange(bs, dtype=torch.int64, device=dev)
    rq = ((rows + 1) << 32) | (bs - rows)
    ws = ((rows + 1) * (pool * slots) - 1).int()
    backing = torch.arange(bs * (bs + 7), dtype=torch.int64, device=dev)
    pages = (backing + (1 << 35)).reshape(bs, bs + 7)[:, 2 : bs + 2]
    outs = _make_outputs(bs, plans, dev, req_dtype=torch.int64, fill=-7)
    _assert_matches_ref(ws, rq, pages, outs, pool, slots, force_cpu_ref=True)
    # Every row selects its diagonal page and the last slot on that page.
    for idx in range(plans):
        assert torch.equal(outs[4 * idx], rq)
        assert torch.equal(
            outs[4 * idx + 3], pages.diagonal() * slots + slots - 1
        )


@pytest.mark.parametrize("dev_kind", ["cpu", "accel"])
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_empty_batch_returns_before_fourth_plan_assertion(dev_kind):
    reference, candidate = _get_ops()
    dev = "cpu" if dev_kind == "cpu" else cfg.device
    empty = torch.empty(0, dtype=torch.int32, device=dev)
    pages = torch.empty((0, 1), dtype=torch.int32, device=dev)
    for op in (reference, candidate):
        guards = _make_outputs(2, 3, dev, fill=-77)
        optional = torch.full((2,), -88, dtype=torch.int32, device=dev)
        assert (
            op(
                empty,
                empty,
                pages,
                *(g[:0] for g in guards),
                req_out3=optional[:0],
                pool_size=4,
                slots_per_page=16,
            )
            is None
        )
        assert all(torch.all(g == -77) for g in guards)
        assert torch.all(optional == -88)


@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
@pytest.mark.parametrize("plans,slots", [(4, 12), (3, 16), (4, 16)])
def test_cudagraph_capture_and_mutated_replay(plans, slots):
    if torch.device(cfg.device).type != "cuda":
        pytest.skip("CUDAGraph test requires CUDA/ROCm device")
    reference, candidate = _get_ops()
    dev = cfg.device
    bs, pool_size = 96, 4
    ws, rq, pt, alloc = _make_inputs(
        bs, plans, pool_size, slots, 49152, 7, "coding_swebench", torch.int64
    )
    # Preserve the high bits across graph replays.
    rq.add_(1 << 33)
    cand_outs = alloc(dev)
    candidate(
        ws, rq, pt, *cand_outs, pool_size=pool_size, slots_per_page=slots
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate(
            ws, rq, pt, *cand_outs, pool_size=pool_size, slots_per_page=slots
        )
    torch.cuda.synchronize()
    for step in (1, 2, 3):
        ws.copy_(((ws + step * 19) % 49000).to(torch.int32))
        rq.add_(step * 7)
        pt.copy_((pt + step * 13).to(torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        ref_outs = alloc(torch.device("cpu"))
        reference(
            ws.cpu(),
            rq.cpu(),
            pt.cpu(),
            *ref_outs,
            pool_size=pool_size,
            slots_per_page=slots,
        )
        for actual, expected in zip(cand_outs, ref_outs):
            assert torch.equal(actual.cpu(), expected)


@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_multi_stream_concurrency():
    if torch.device(cfg.device).type != "cuda":
        pytest.skip("Multi-stream CUDA test requires CUDA/ROCm device")
    _, candidate = _get_ops()
    dev = cfg.device
    s1, r1, p1, a1 = _make_inputs(65, 3, 4, 16, 32768)
    s2, r2, p2, a2 = _make_inputs(
        130,
        4,
        3,
        7,
        16384,
        5,
        "full_span",
        req_dtype=torch.int64,
        page_offset=100,
    )
    o1, o2 = a1(dev), a2(dev)
    st1, st2 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
    torch.cuda.synchronize()
    with torch.cuda.stream(st1):
        candidate(s1, r1, p1, *o1, pool_size=4, slots_per_page=16)
    with torch.cuda.stream(st2):
        candidate(s2, r2, p2, *o2, pool_size=3, slots_per_page=7)
    st1.synchronize()
    st2.synchronize()
    # Check the first writes without rerunning the candidate.
    reference = get_reference(OP_NAME)
    for ws, rq, pt, alloc, outs, ps, sp in (
        (s1, r1, p1, a1, o1, 4, 16),
        (s2, r2, p2, a2, o2, 3, 7),
    ):
        expected = alloc("cpu")
        reference(
            ws.cpu(),
            rq.cpu(),
            pt.cpu(),
            *expected,
            pool_size=ps,
            slots_per_page=sp,
        )
        for actual, wanted in zip(outs, expected):
            assert torch.equal(actual.cpu(), wanted)


@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_page_table_srd_2gib_byte_offset_boundary():
    """Exercise a page-table row offset above 2 GiB within a single wave."""
    _, candidate = _get_ops()
    dev = cfg.device
    bs, cols = 64, 4_300_000
    pt = torch.empty((bs, cols), dtype=torch.int64, device=dev)
    ws = torch.full((bs,), 4 * 16 * 3 + 4 * 5, dtype=torch.int32, device=dev)
    rq = torch.arange(bs, dtype=torch.int32, device=dev)
    pt[:, 3] = torch.arange(bs, dtype=torch.int64, device=dev) + 900_000
    outs = _make_outputs(bs, 3, dev, fill=0)
    candidate(ws, rq, pt, *outs, pool_size=4, slots_per_page=16)
    expected_loc = (
        torch.arange(bs, dtype=torch.int64, device=dev) + 900_000
    ) * 16 + 5
    assert torch.equal(outs[3], expected_loc)
    assert torch.equal(outs[7], expected_loc)
    assert torch.equal(outs[11], expected_loc)


@pytest.mark.parametrize("plans", [3, 4])
@pytest.mark.update_kpool_write_plan_cuda_graph_multi_decode
def test_large_signed_quotients(plans):
    # Truncate signed quotients toward zero, as in the Triton Golden.
    _, candidate = _get_ops()
    dev = cfg.device
    pool, slots = 3, 715827883
    starts = torch.tensor(
        [-(2**31), -1, 0, 1, 2**31 - 2, 2**31 - 1], dtype=torch.int32
    )
    requests = torch.arange(len(starts), dtype=torch.int64) + (1 << 33)
    pages = torch.arange(1, len(starts) + 1, dtype=torch.int32)[:, None]
    block = torch.div(starts.long(), pool, rounding_mode="trunc")
    # pool * slots exceeds abs(INT_MIN), so every row addresses column 0.
    loc = pages[:, 0].long() * slots + torch.fmod(block, slots)
    expected = [requests, starts, (block * pool).int(), loc] * plans
    outputs = [torch.full_like(t, -1, device=dev) for t in expected]
    assert (
        candidate(
            starts.to(dev),
            requests.to(dev),
            pages.to(dev),
            *outputs,
            pool_size=pool,
            slots_per_page=slots,
        )
        is None
    )
    for actual, want in zip(outputs, expected):
        assert actual.dtype == want.dtype
        assert torch.equal(actual.cpu(), want)

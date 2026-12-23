# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integer-exact checks for SGLang's in-place KPool write-plan update."""

import pytest
import torch

from benchmark.test_update_kpool_write_plan_cuda_graph import SHAPES
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)
from flaggems_sglang.runtime import torch_device_fn

from . import conftest as cfg

OP = "update_kpool_write_plan_cuda_graph"

OUTPUT_NAMES = (
    "req_out",
    "write_start_out",
    "tail_logical_start_out",
    "write_loc_out",
    "pool_seqlens_per_q_out",
    "seqlens_per_q_out",
)


def _outputs(bs, kpool, n, per_q, device, *, strided=False, capacity_extra=0):
    count = (n + kpool - 1) // kpool
    loc_storage = torch.full(
        (bs, count + (3 if strided else 0)),
        -777,
        device=device,
        dtype=torch.int64,
    )
    capacity = bs + capacity_extra
    return dict(
        req_out=torch.full(
            (capacity,), -777, device=device, dtype=torch.int64
        ),
        write_start_out=torch.full(
            (capacity,), -777, device=device, dtype=torch.int32
        ),
        tail_logical_start_out=torch.full(
            (capacity,), -777, device=device, dtype=torch.int32
        ),
        write_loc_out=loc_storage[:, :count],
        pool_seqlens_per_q_out=(
            torch.full((capacity * n,), -777, device=device, dtype=torch.int32)
            if per_q
            else None
        ),
        seqlens_per_q_out=(
            torch.full((capacity * n,), -777, device=device, dtype=torch.int32)
            if per_q
            else None
        ),
    )


def make_write_plan_inputs(
    bs,
    kpool,
    n,
    per_q,
    *,
    device,
    dtype=torch.int32,
    index_page_size=64,
    context_len=4096,
    strided=False,
    capacity_extra=0,
    seed=17,
):
    """Distinct page rows for boundary, stride and addressing regressions."""
    boundary = index_page_size * kpool
    starts = [0, kpool - 1, kpool, boundary - 1, boundary, context_len - n]
    ws = torch.tensor(
        [starts[b % len(starts)] for b in range(bs)],
        device=device,
        dtype=dtype,
    )
    req = (torch.arange(bs, device=device, dtype=torch.int64) * 7 + seed) % (
        max(bs, 1) + 23
    )
    cols = max(kpool, (context_len + boundary - 1) // boundary * kpool)
    rows = bs * n
    # Every row differs, so accidentally indexing b instead of b*N fails.
    table = (
        (
            torch.arange(rows, device=device, dtype=torch.int64)[:, None] * 11
            + torch.arange(cols, device=device, dtype=torch.int64)[None, :] * 3
            + seed
        )
        % 4093
        + 1
    ) * kpool
    table = table.to(torch.int32)
    if strided:
        storage = table.new_full((rows, cols + 7), -999)
        storage[:, :cols].copy_(table)
        table = storage[:, :cols]
    return dict(
        write_start=ws,
        req_pool_indices=req,
        real_page_table=table,
        kpool=kpool,
        num_draft_tokens=n,
        index_page_size=index_page_size,
        **_outputs(
            bs,
            kpool,
            n,
            per_q,
            device,
            strided=strided,
            capacity_extra=capacity_extra,
        ),
    )


# Cases are (mode, batch, draft window, context, graph layout, padding),
# shared directly with benchmark/test_update_kpool_write_plan_cuda_graph.py,
# plus small/boundary micro-batch cases preserved here for full unit coverage.
_SPEC_MODES = ("target_verify", "draft_extend_v2")
_BOUNDARY_CASES = (
    [
        (mode, bs, n, 32768, True, 0)
        for mode in _SPEC_MODES
        for n in (6, 9)
        for bs in (1, 2, 4)
    ]
    + [
        # N=4/5 straddle the single-close fallback / wide_per_q / direct Triton boundary.
        (mode, bs, n, 32768, True, 0)
        for mode in _SPEC_MODES
        for n in (4, 5)
        for bs in (1, 16, 48)
    ]
    + [("decode", bs, 1, 32768, True, 0) for bs in (1, 2, 4, 8, 16, 32)]
    + [
        (mode, 3, n, 4096, False, 0)
        for mode, n in (
            ("decode", 1),
            ("target_verify", 6),
            ("draft_extend_v2", 9),
        )
    ]
    + [
        (mode, 1, n, 1_048_576, True, 0)
        for mode, n in (
            ("decode", 1),
            ("target_verify", 6),
            ("draft_extend_v2", 6),
        )
    ]
)
_FLASH_CASES = list(
    dict.fromkeys([tuple(case) for case in SHAPES] + _BOUNDARY_CASES)
)


def _case(mode, bs, n, context, graph, padding):
    device = cfg.device
    per_q = mode in _SPEC_MODES
    active = bs - padding
    offset = 0 if mode == "target_verify" else n
    longest = context - 65 if graph else context - n + offset
    lengths = [longest - (i * 997) % (longest - n) for i in range(active)]
    if graph and context == 1_048_576:
        lengths[1:] = [
            32768 - ((i * 997 - 1) % (32767 - n) + 1) for i in range(1, active)
        ]
    starts = [length - offset for length in lengths]
    if padding:
        fill_length = n + 4 if mode == "draft_extend_v2" else 1
        starts.extend([fill_length - offset] * padding)
    requests = [(i * 7 + 17) % 512 + 1 for i in range(active)] + [0] * padding

    # Start from compact physical pages, then encode the project's four
    # token pages per group. Every query of a request sees the same row.
    extra = (4 + (n if per_q else 0)) if graph else 0
    cols = (context + extra + 63) // 64
    packed = torch.arange(
        1, bs * cols + 1, device=device, dtype=torch.int32
    ).view(bs, cols)
    pages = packed[:, :, None] * 4 + torch.arange(
        4, device=device, dtype=torch.int32
    )
    pages[active:] = 0
    return dict(
        write_start=torch.tensor(starts, device=device, dtype=torch.int32),
        req_pool_indices=torch.tensor(
            requests, device=device, dtype=torch.int64
        ),
        real_page_table=pages.view(bs, -1).repeat_interleave(n, dim=0),
        kpool=4,
        num_draft_tokens=n,
        index_page_size=16,
        **_outputs(bs, 4, n, per_q, device),
    )


_CASE_FACTORIES = [lambda args=args: _case(*args) for args in _FLASH_CASES]
CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


def _assert_flash_layout(case, inputs):
    """Check the reference against the installed compact-page addressing."""
    mode, bs, n, context, graph, padding = case
    assert inputs["write_start"].dtype == torch.int32
    assert inputs["req_pool_indices"].dtype == torch.int64
    assert inputs["kpool"] == 4 and inputs["index_page_size"] == 16
    assert (inputs["seqlens_per_q_out"] is None) == (mode == "decode")
    ws = inputs["write_start"]
    table = inputs["real_page_table"]
    assert table.dtype == torch.int32 and table.is_contiguous()
    assert table.shape[0] == bs * n
    assert torch.all(ws >= 0)
    if graph:
        assert table.shape[1] == (context // 64 + 1) * 4
        offset = 0 if mode == "target_verify" else n
        assert ws[0] == context - 65 - offset
        if context == 1_048_576:
            assert torch.all(ws[1:] < 32768)
            assert torch.all(ws + n <= context)
    else:
        assert ws.max() + n == context
        assert table.shape[1] == context // 64 * 4
    if padding:
        padded_start = {"decode": 0, "target_verify": 1, "draft_extend_v2": 4}
        assert ws[-1] == padded_start[mode]
        assert inputs["req_pool_indices"][-1] == 0
        assert not table[-n:].any()

    # Installed kernels.py indexes compact pages directly and flattens both
    # candidate outputs. Check all locations without the project's column clamp.
    assert torch.equal(table, table[::n].repeat_interleave(n, dim=0))
    packed = table[::n, ::4] // 4
    pools = ws.long()[:, None] // 4 + torch.arange(
        (n + 3) // 4, device=ws.device
    )
    expected = packed.gather(1, pools // 16) * 16 + pools % 16
    assert torch.equal(inputs["write_loc_out"], expected)
    assert torch.equal(inputs["tail_logical_start_out"], pools[:, 0] * 4)


def _reference_inputs(inputs):
    device = "cpu" if cfg.TO_CPU else cfg.device
    return {
        name: (
            value.to(device).clone()
            if isinstance(value, torch.Tensor)
            else value
        )
        for name, value in inputs.items()
    }


def _assert_state(actual, expected, original=None):
    for name, value in actual.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(
                value.cpu(), expected[name].cpu(), atol=0, rtol=0
            )
            if original is not None and name not in OUTPUT_NAMES:
                torch.testing.assert_close(
                    value.cpu(), original[name].cpu(), atol=0, rtol=0
                )


@pytest.mark.update_kpool_write_plan_cuda_graph
@pytest.mark.parametrize("case_idx", CORRECTNESS_CASES)
def test_update_kpool_write_plan_cuda_graph(case_idx):
    inputs = _CASE_FACTORIES[case_idx]()
    check = inputs.pop("check", None)
    reference = get_reference(OP)
    expected_inputs = _reference_inputs(inputs)
    # Only tensors need copying: structured/scalar arguments retain identity.
    expected = reference(**expected_inputs)
    candidate = get_candidate(OP, reference=reference)
    actual = candidate(**inputs)
    if check is not None:
        check(actual, expected)
    else:
        assert actual is expected is None
        _assert_state(inputs, expected_inputs)
        _assert_flash_layout(_FLASH_CASES[case_idx], expected_inputs)


@pytest.mark.update_kpool_write_plan_cuda_graph
def test_write_plan_community_multi_pool():
    inputs = make_write_plan_inputs(2, 4, 6, True, device=cfg.device)
    inputs["write_start"].copy_(
        torch.tensor([3, 255], dtype=torch.int32, device=cfg.device)
    )
    inputs["req_pool_indices"].copy_(
        torch.tensor([7, 11], dtype=torch.int64, device=cfg.device)
    )
    table = torch.zeros((12, 8), dtype=torch.int32, device=cfg.device)
    table[:6, 0], table[:6, 4] = 8, 12
    table[6:, 0], table[6:, 4] = 20, 24
    inputs["real_page_table"] = table
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    assert candidate(**inputs) is None
    expected = {
        "req_out": [7, 11],
        "write_start_out": [3, 255],
        "tail_logical_start_out": [0, 252],
        "write_loc_out": [[128, 129], [383, 384]],
        "seqlens_per_q_out": list(range(4, 10)) + list(range(256, 262)),
        "pool_seqlens_per_q_out": [1, 1, 1, 1, 2, 2, 64, 64, 64, 64, 65, 65],
    }
    for name, values in expected.items():
        torch.testing.assert_close(
            inputs[name].cpu(),
            torch.tensor(values, dtype=inputs[name].dtype),
            atol=0,
            rtol=0,
        )


@pytest.mark.update_kpool_write_plan_cuda_graph
@pytest.mark.parametrize("per_q", [False, True])
@pytest.mark.parametrize("page_size", [16, 64, 128])
def test_write_plan_table_clamp_and_int64_locations(per_q, page_size):
    inputs = make_write_plan_inputs(
        3,
        4,
        6,
        per_q,
        device=cfg.device,
        index_page_size=page_size,
    )
    # Force last-column clamp and ensure output locations exceed 32 bits.
    inputs["write_start"].fill_(131071)
    inputs["real_page_table"] = torch.full(
        (18, 3), (1 << 31) - 4, dtype=torch.int32, device=cfg.device
    )
    expected = _reference_inputs(inputs)
    reference = get_reference(OP)
    reference(**expected)
    assert get_candidate(OP, reference=reference)(**inputs) is None
    _assert_state(inputs, expected)


@pytest.mark.update_kpool_write_plan_cuda_graph
@pytest.mark.parametrize(
    "bs,n,per_q", [(1, 1, False), (2, 6, True), (33, 9, True)]
)
def test_write_plan_graph_replay_updates(bs, n, per_q):
    inputs = make_write_plan_inputs(
        bs,
        4,
        n,
        per_q,
        device=cfg.device,
        strided=True,
        capacity_extra=5,
    )
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    if not reference_mode_enabled():
        device = inputs["write_start"].device
        graph_type = getattr(
            torch_device_fn,
            (
                "NPUGraph"
                if device.type == "npu"
                else ("MUSAGraph" if device.type == "musa" else "CUDAGraph")
            ),
            None,
        )
        if graph_type is None:
            pytest.skip("Device does not expose the graph replay API")
        current = torch_device_fn.current_stream(device)
        stream = torch_device_fn.Stream(device=device)
        stream.wait_stream(current)
        with torch_device_fn.stream(stream):
            candidate(**inputs)
            graph = graph_type()
            with torch_device_fn.graph(graph, stream=stream):
                candidate(**inputs)
        current.wait_stream(stream)

    for step in range(3):
        inputs["write_start"].add_(63 + step)
        inputs["req_pool_indices"].add_(1)
        inputs["real_page_table"].add_(4)
        for name in OUTPUT_NAMES:
            if inputs[name] is not None:
                inputs[name].fill_(-777)
        expected = _reference_inputs(inputs)
        reference(**expected)
        if reference_mode_enabled():
            candidate(**inputs)
        else:
            graph.replay()
            torch_device_fn.synchronize()
        _assert_state(inputs, expected)


@pytest.mark.update_kpool_write_plan_cuda_graph
@pytest.mark.parametrize("invalid", ["shape", "stride", "one-per-q"])
def test_write_plan_upstream_assertions(invalid):
    inputs = make_write_plan_inputs(2, 4, 6, True, device=cfg.device)
    if invalid == "shape":
        inputs["write_loc_out"] = inputs["write_loc_out"][:, :1]
    elif invalid == "stride":
        inputs["write_loc_out"] = torch.empty(
            (2, 4), device=cfg.device, dtype=torch.int64
        )[:, ::2]
    else:
        inputs["seqlens_per_q_out"] = None
    candidate = get_candidate(OP, reference=get_reference(OP))
    with pytest.raises(AssertionError):
        candidate(**inputs)


@pytest.mark.update_kpool_write_plan_cuda_graph
def test_write_plan_large_row_offset():
    # Upstream explicitly promotes b*N to int64 before multiplying by stride.
    # Allocate a padded table whose last row offset exceeds signed int32.
    # Only four entries per row are initialized/read; no full-buffer fill.
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    bs, row_stride = 2050, 1 << 20
    required = ((bs - 1) * row_stride + 4) * 4
    free, _ = torch_device_fn.mem_get_info()
    if free < required + (1 << 30):
        pytest.skip("64-bit row-offset regression needs about 8 GiB free VRAM")
    inputs = make_write_plan_inputs(bs, 4, 1, False, device=cfg.device)
    table = torch.empty_strided(
        (bs, 4), (row_stride, 1), dtype=torch.int32, device=cfg.device
    )
    table.copy_(inputs["real_page_table"][:, :4])
    inputs["real_page_table"] = table
    inputs["write_start"].fill_(3)
    expected = _reference_inputs(inputs)
    reference(**expected)
    assert candidate(**inputs) is None
    _assert_state(inputs, expected)


@pytest.mark.update_kpool_write_plan_cuda_graph
def test_write_plan_backing_storage_range_changes():
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    inputs = make_write_plan_inputs(9, 4, 6, True, device=cfg.device)
    candidate(**inputs)
    table = inputs["real_page_table"]
    free, _ = torch_device_fn.mem_get_info()
    if free < 3 * (1 << 30):
        pytest.skip("backing-storage class regression needs 3 GiB free VRAM")
    # Same logical shape, strides and pointer alignment; only storage class
    # changes. The native HCU compiler uses this class for buffer addressing.
    storage = table.new_empty((1 << 29) + table.numel())
    expanded = storage[: table.numel()].view_as(table)
    expanded.copy_(table)
    inputs["real_page_table"] = expanded
    expected = _reference_inputs(inputs)
    reference(**expected)
    assert candidate(**inputs) is None
    _assert_state(inputs, expected)
    # Switching back must safely reuse the small-storage native entry.
    inputs["real_page_table"] = table
    expected = _reference_inputs(inputs)
    reference(**expected)
    assert candidate(**inputs) is None
    _assert_state(inputs, expected)


@pytest.mark.update_kpool_write_plan_cuda_graph
@pytest.mark.parametrize("bs", [7, 8, 9, 63, 64, 65])
@pytest.mark.parametrize("n", [1, 6, 9])
@pytest.mark.parametrize("seed", [3, 97])
def test_write_plan_fresh_shifted_storage(bs, n, seed):
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    for shifted in (False, True):
        inputs = make_write_plan_inputs(
            bs,
            4,
            n,
            n != 1,
            device=cfg.device,
            strided=True,
            capacity_extra=3,
            seed=seed,
        )
        guarded = []
        if shifted:
            for name, value in list(inputs.items()):
                if not isinstance(value, torch.Tensor):
                    continue
                # Preserve every stride while changing allocation alignment.
                size = 1 + sum(
                    (length - 1) * stride
                    for length, stride in zip(value.shape, value.stride())
                )
                storage = value.new_full((size + 2,), -999)
                view = storage.as_strided(value.shape, value.stride(), 1)
                view.copy_(value)
                inputs[name] = view
                guarded.append(storage)
        expected = _reference_inputs(inputs)
        reference(**expected)
        assert candidate(**inputs) is None
        _assert_state(inputs, expected)
        for storage in guarded:
            assert storage[0].item() == storage[-1].item() == -999


@pytest.mark.update_kpool_write_plan_cuda_graph
@pytest.mark.parametrize(
    "kpool,n,page_size", [(1, 18, 16), (4, 68, 16), (4, 64, 16), (1, 5, 5)]
)
@pytest.mark.parametrize("per_q", [False, True])
def test_write_plan_wide_candidate_window(kpool, n, page_size, per_q):
    # C>P spans up to three or more groups; C==P is the endpoint shortcut
    # boundary. Starts include just before a page boundary in each batch.
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    inputs = make_write_plan_inputs(
        6,
        kpool,
        n,
        per_q,
        index_page_size=page_size,
        device=cfg.device,
        strided=True,
        capacity_extra=3,
    )
    expected = _reference_inputs(inputs)
    reference(**expected)
    assert candidate(**inputs) is None
    _assert_state(inputs, expected)
    loc = inputs["write_loc_out"]
    assert torch.all(loc._base[:, loc.shape[1] :] == -777)


@pytest.mark.update_kpool_write_plan_cuda_graph
def test_write_plan_cached_launch_rejects_cpu_pointer():
    reference = get_reference(OP)
    candidate = get_candidate(OP, reference=reference)
    inputs = make_write_plan_inputs(9, 4, 6, True, device=cfg.device)
    candidate(**inputs)
    if reference_mode_enabled():
        return
    inputs["req_pool_indices"] = inputs["req_pool_indices"].cpu()
    with pytest.raises(
        (ValueError, RuntimeError), match="cpu tensor|cannot be accessed"
    ):
        candidate(**inputs)

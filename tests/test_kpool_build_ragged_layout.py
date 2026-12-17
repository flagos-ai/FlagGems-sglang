# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare device implementations with the PyTorch reference."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.kpool_build_ragged_layout import (
    kpool_build_ragged_layout as triton_baseline,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)

reference = get_reference("kpool_build_ragged_layout")
VERSIONS = ("v0", "v1", "v2")
pytestmark = [
    pytest.mark.kpool_build_ragged_layout,
    pytest.mark.skipif(
        not torch.get_device_module(flaggems_sglang.device).is_available(),
        reason="kpool_build_ragged_layout correctness requires an accelerator",
    ),
]


def _case(code, suffix, pages, queries, slots=16, unaligned=True, padding=0):
    params = dict(
        pages=pages, queries=queries, slots=slots, unaligned=unaligned
    )
    if padding:
        params["padding"] = padding
    return {
        "code": code,
        "id": "kpool_build_ragged_layout-" + suffix,
        "priority": 0 if code in ("K01", "K02", "K03", "K04") else 2,
        "params": params,
    }


# K01-K04: GLM EXTEND; K05-K06: community planner; K07-K17: coverage.
CORRECTNESS_CASES = [
    _case("K01", "432490f865", [1024], [6144]),
    _case("K02", "a0b3112fb9", [992], [8192]),
    _case("K03", "ac3a0a0730", [976, 976], [4096, 4096]),
    _case("K04", "f1a6fab4c6", [992, 992], [4096, 4096]),
    _case("K05", "9f306638d4", [0, 1], [1, 2], slots=64, unaligned=False),
    _case("K06", "b4443a0ec1", [1, 1], [3, 5], slots=64, unaligned=False),
    _case("K07", "55d760bdbb", [128], [128]),
    _case("K08", "7650b7ec9e", [1] * 128, [1] * 128),
    _case("K09", "9cc572a9fb", [0, 2, 1], [0, 1, 3]),
    _case("K10", "c12d7a61a5", [129], [129]),
    _case("K11", "f244c55c3a", [127], [127]),
    _case("K12", "91027da6ce", [4096], [32768]),
    _case("K13", "e0b1579d48", [16384], [131072], unaligned=False),
    _case("K14", "f00ddfc2ad", [2048] * 4, [8192] * 4),
    _case("K15", "e65c8e227e", [1024] * 16, [4096] * 16, unaligned=False),
    _case(
        "K16",
        "4f856abc01",
        [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
        [2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384],
        slots=64,
    ),
    _case("K17", "082895dbd8", [1025] * 33, [4097] * 33, padding=7),
]


def _inputs(case, device):
    params = case["params"]
    pages, queries, slots = params["pages"], params["queries"], params["slots"]
    rows = len(pages)
    width = max([1] + pages) + params.get("padding", 0)
    table_rows = rows + params.get("extra_rows", 0)
    dtype = getattr(torch, params.get("table_dtype", "int32"))
    table = torch.arange(table_rows * width, dtype=dtype).reshape(
        table_rows, width
    )
    page_starts = [sum(pages[:i]) for i in range(rows)]
    query_starts = [sum(queries[:i]) for i in range(rows)]
    lengths = [
        max(0, pages[i] * slots - j)
        for i in range(rows)
        for j in range(queries[i])
    ]

    def planner(values):
        if params["unaligned"]:
            return torch.tensor(
                [-9] + values, dtype=torch.int32, device=device
            )[1:]
        return torch.tensor(values, dtype=torch.int32, device=device)

    return (
        table.to(device),
        planner(page_starts),
        planner(pages),
        planner(query_starts),
        planner(queries),
        planner(lengths),
        slots,
        sum(pages),
        sum(queries),
    )


def _check(args):
    assert args[0].device.type in ("cuda", "npu") or (
        flaggems_sglang.vendor_name == "enflame"
        and args[0].device.type == "gcu"
    ), "Comparisons run on device"
    before = [value.clone() for value in args[:6]]
    expected = reference(*args)
    baseline = triton_baseline(*args)
    candidate = get_candidate("kpool_build_ragged_layout", reference=reference)
    actual = candidate(*args)
    for output, ref, initial in zip(actual, expected, baseline):
        assert output.device == ref.device == initial.device == args[0].device
        assert output.dtype == ref.dtype == initial.dtype
        torch.testing.assert_close(output, ref, rtol=0, atol=0)
        torch.testing.assert_close(initial, ref, rtol=0, atol=0)
    for value, original in zip(args[:6], before):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case", CORRECTNESS_CASES, ids=[c["id"] for c in CORRECTNESS_CASES]
)
def test_kpool_build_ragged_layout(case, monkeypatch):
    args = _inputs(case, torch.device(flaggems_sglang.device))
    for version in VERSIONS:
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        _check(args)


# Correctness-only stress cases: repeated prefix sums, nonuniform counts,
# page-only/query-only rows, padded table rows/columns and int64 page IDs.
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("rows", [1, 3, 32, 33, 64, 129])
@pytest.mark.parametrize("kind", ["mixed", "page_only", "query_only"])
def test_nonuniform_layout(rows, kind, version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    pages = [(i * 7 + 1) % 4 for i in range(rows)]
    queries = [(i * 3 + 2) % 5 for i in range(rows)]
    if kind == "page_only":
        queries = [0] * rows
    elif kind == "query_only":
        pages = [0] * rows
    # Trailing empty row exercises the upper bound at repeated final starts.
    if rows > 1:
        pages[-1] = queries[-1] = 0
    case = {
        "params": {
            "pages": pages,
            "queries": queries,
            "slots": 64,
            "unaligned": True,
            "padding": 5,
            "extra_rows": 2,
            "table_dtype": "int64",
        }
    }
    _check(_inputs(case, torch.device(flaggems_sglang.device)))


def test_invalid_version(monkeypatch):
    if reference_mode_enabled() or flaggems_sglang.vendor_name not in (
        "hygon",
        "ascend",
    ):
        pytest.skip("Version validation belongs to Hygon/Ascend dispatch")
    candidate = get_candidate("kpool_build_ragged_layout", reference=reference)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "typo")
    args = _inputs(CORRECTNESS_CASES[0], torch.device(flaggems_sglang.device))
    with pytest.raises(ValueError):
        candidate(*args)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("rows", [3, 64])
@pytest.mark.parametrize("work", ["pages", "queries"])
def test_skewed_long_row(rows, work, version, monkeypatch):
    """A long row must stay correct when the bounded grid needs >1 tile."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    pages = [0] * rows
    queries = [0] * rows
    pages[1] = 8193 if work == "pages" else 3
    queries[rows - 2] = 8193 if work == "queries" else 3
    case = {
        "params": {
            "pages": pages,
            "queries": queries,
            "slots": 16,
            "unaligned": True,
        }
    }
    _check(_inputs(case, torch.device(flaggems_sglang.device)))


def test_default_version(monkeypatch):
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    _check(_inputs(CORRECTNESS_CASES[4], torch.device(flaggems_sglang.device)))


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("table_dtype", ["int32", "int64"])
def test_changing_layouts(version, table_dtype, monkeypatch):
    """Reused kernels must consume the current shape, pointers and contents."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    layouts = [
        ([17], [33], 0, False),
        ([0, 7, 2], [3, 0, 18], 5, True),
        ([4, 1], [2, 31], 1, False),
        ([17], [33], 0, True),
    ]
    for step, (pages, queries, padding, unaligned) in enumerate(layouts):
        case = {
            "params": {
                "pages": pages,
                "queries": queries,
                "slots": 16,
                "padding": padding,
                "unaligned": unaligned,
                "table_dtype": table_dtype,
            }
        }
        args = _inputs(case, torch.device(flaggems_sglang.device))
        args[0].add_((step + 1) * 1000)
        _check(args)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "rows,uniform", [(17, True), (33, True), (129, True), (33, False)]
)
def test_decode_groups(rows, uniform, version, monkeypatch):
    """Exercise contiguous decode groups, partial groups and ragged fallback."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    queries = [1] * rows if uniform else [0, 2] * (rows // 2) + [1]
    case = {
        "params": {
            "pages": [1] * rows,
            "queries": queries,
            "slots": 16,
            "unaligned": True,
            "extra_rows": 2,
            "table_dtype": "int64",
        }
    }
    _check(_inputs(case, torch.device(flaggems_sglang.device)))


def test_known_layout(monkeypatch):
    """Check the independent reference and device code against explicit values."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    device = torch.device(flaggems_sglang.device)
    args = list(
        _inputs(_case("example", "example", [2, 1], [1, 3], slots=4), device)
    )
    args[0] = torch.tensor(
        [[10, 11, 99], [20, 99, 99]], dtype=torch.int32, device=device
    )
    args[5] = torch.tensor([5, 1, 3, 4], dtype=torch.int32, device=device)
    expected = ([10, 11, 20], [0, 8, 8, 8], [5, 9, 11, 12])
    candidate = get_candidate("kpool_build_ragged_layout", reference=reference)
    for implementation in (reference, triton_baseline, candidate):
        for actual, values in zip(implementation(*args), expected):
            torch.testing.assert_close(
                actual,
                torch.tensor(values, dtype=actual.dtype, device=device),
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("counts", [[], [0, 0]])
def test_empty_layout(version, counts, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = _case("empty", "empty", counts, counts)
    _check(_inputs(case, torch.device(flaggems_sglang.device)))

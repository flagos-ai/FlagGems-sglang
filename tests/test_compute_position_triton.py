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

"""Correctness test for attention/compute_position_triton."""

import os

import pytest
import torch

import flaggems_sglang
from baseline import compute_position_triton as workload
from flaggems_sglang.ops.compute_position_triton import (
    compute_position_triton as triton_baseline,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

# ---------------------------------------------------------------------------
# Tolerance helper (from kernel-comp-baseline/harness/correctness.py)
# ---------------------------------------------------------------------------

_TOLERANCES = {
    torch.float32: dict(atol=1e-4, rtol=1e-4),
    torch.bfloat16: dict(atol=1.5e-2, rtol=1.5e-2),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
}
_DEFAULT_TOLERANCE = dict(atol=1e-2, rtol=1e-2)


def assert_close(actual, expected, *, dtype=None, **overrides):
    tol = dict(
        _TOLERANCES.get(
            dtype if dtype is not None else expected.dtype, _DEFAULT_TOLERANCE
        )
    )
    tol.update(overrides)
    torch.testing.assert_close(
        actual.to(torch.float32) if actual.dtype.is_floating_point else actual,
        (
            expected.to(torch.float32)
            if expected.dtype.is_floating_point
            else expected
        ),
        **tol,
    )


# ---------------------------------------------------------------------------
# Cases (from
# inherited workload shapes and additional Triton boundary cases)
# ---------------------------------------------------------------------------


def _check(actual, expected):
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def _case(bs, max_len=128, with_prefix=True, seed=0):
    g = create_generator(cfg.device, seed=seed)
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device sampling rejects a CPU generator; draw on CPU then move.
        seq_lens = torch.randint(
            1,
            max_len + 1,
            (bs,),
            dtype=torch.int32,
            device=g.device,
            generator=g,
        ).to(cfg.device)
    else:
        seq_lens = torch.randint(
            1,
            max_len + 1,
            (bs,),
            dtype=torch.int32,
            device=cfg.device,
            generator=g,
        )
    if with_prefix:
        if flaggems_sglang.vendor_name == "enflame":
            prefix = torch.randint(
                0, 4096, (bs,), dtype=torch.int32, device=g.device, generator=g
            ).to(cfg.device)
        else:
            prefix = torch.randint(
                0,
                4096,
                (bs,),
                dtype=torch.int32,
                device=cfg.device,
                generator=g,
            )
    else:
        prefix = torch.empty(0, dtype=torch.int32, device=cfg.device)
    return dict(
        extend_prefix_lens=prefix,
        extend_seq_lens=seq_lens,
        extend_seq_lens_sum=int(seq_lens.sum()),
        check=_check,
    )


_CASE_FACTORIES = [
    lambda: _case(1),
    lambda: _case(16, seed=1),
    lambda: _case(64, with_prefix=False, seed=2),
    lambda: _case(129, max_len=512, seed=3),
]

CORRECTNESS_CASES = list(range(len(_CASE_FACTORIES)))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_idx", range(len(CORRECTNESS_CASES)))
@pytest.mark.compute_position_triton
def test_compute_position_triton(case_idx):
    # Build only this case; a module-level list would allocate
    # every case's tensors at import time.
    case = _CASE_FACTORIES[case_idx]()
    reference = get_reference("compute_position_triton")
    check = (
        case.pop("check", None)
        if isinstance(case, dict) and "check" in case
        else None
    )
    kwargs = case if isinstance(case, dict) else {}

    # Reference
    expected = reference(**kwargs)

    # Operator under test
    try:
        candidate = get_candidate(
            "compute_position_triton", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("attention/compute_position_triton ops module not found")
        return

    try:
        actual = candidate(**kwargs)
    except NotImplementedError:
        pytest.skip("attention/compute_position_triton not yet implemented")
        return

    # Compare
    if check is not None:
        check(actual, expected)
    elif isinstance(expected, torch.Tensor):
        assert_close(actual, expected)
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected):
            if isinstance(e, torch.Tensor):
                assert_close(a, e)
    # Restore check for reuse
    if check is not None:
        case["check"] = check


# P01-P20 also run in the performance suite.
# C01-C35 run only here to cover the remaining input shapes.
POSITION_CASES = [
    ("P01", (1,) * 129, 0, "int32"),
    ("P02", (7,) * 129, 0, "int32"),
    ("P03", tuple((73 * i) % 512 + 1 for i in range(1024)), 17, "int32"),
    ("P04", (4,) * 129, 1, "int32"),
    ("P05", (1,) * 129, 131000, "int32"),
    ("P06", tuple((73 * i) % 512 + 1 for i in range(256)), 17, "int32"),
    ("P07", (4,) * 129, 131000, "int32"),
    ("P08", (1,) * 129, 1, "int32"),
    ("P09", (7,) * 129, 131000, "int32"),
    ("P10", tuple((73 * i) % 512 + 1 for i in range(129)), 17, "int32"),
    ("P11", (7,) * 129, 1, "int32"),
    ("P12", (4,) * 129, 0, "int32"),
    (
        "P13",
        tuple(i % 3 for i in range(512)),
        2147483665,
        "int64",
    ),
    (
        "P14",
        tuple(i % 3 for i in range(511)),
        2147483665,
        "int64",
    ),
    (
        "P15",
        tuple(i % 3 for i in range(513)),
        2147483665,
        "int64",
    ),
    ("P16", (65536,) * 1, 55296, "int32"),
    ("P17", (131072,) * 1, 55296, "int32"),
    ("P18", (256,) * 256, 55296, "int32"),
    ("P19", (64,) * 1024, 55296, "int32"),
    (
        "P20",
        tuple((73 * i) % 512 + 1 for i in range(1024)),
        4294967294,
        "int64",
    ),
    # Correctness-only cases.
    ("C01", (512,) * 1, 0, "int32"),
    ("C02", (4096,) * 2, 55296, "int32"),
    ("C03", (6144,) * 1, 55296, "int32"),
    ("C04", (8192,) * 1, 55296, "int32"),
    ("C05", (1,) * 1, 17, "int32"),
    ("C06", (4,) * 3, 1, "int32"),
    ("C07", (1,) * 1, 131000, "int32"),
    ("C08", (4,) * 1, 131000, "int32"),
    ("C09", (4,) * 3, 0, "int32"),
    ("C10", (7,) * 1, 131000, "int32"),
    ("C11", (7,) * 1, 1, "int32"),
    ("C12", (7,) * 1, 0, "int32"),
    ("C13", tuple((73 * i) % 128 + 1 for i in range(16)), 17, "int32"),
    ("C14", tuple((73 * i) % 512 + 1 for i in range(64)), 17, "int32"),
    ("C15", (1,) * 3, 1, "int32"),
    ("C16", (1,) * 1, 1, "int32"),
    ("C17", (1,) * 3, 0, "int32"),
    ("C18", (1,) * 3, 131000, "int32"),
    ("C19", (1,) * 1, 0, "int32"),
    ("C20", (4,) * 1, 0, "int32"),
    ("C21", tuple((73 * i) % 512 + 1 for i in range(8)), 17, "int32"),
    ("C22", (7,) * 3, 0, "int32"),
    ("C23", (7,) * 3, 1, "int32"),
    ("C24", (4,) * 3, 131000, "int32"),
    ("C25", (4,) * 1, 1, "int32"),
    ("C26", (7,) * 3, 131000, "int32"),
    ("C27", tuple((73 * i) % 128 + 1 for i in range(64)), None, "int32"),
    ("C28", (0,) * 1, None, "int32"),
    ("C29", (8193,) * 1, None, "int32"),
    ("C30", (511,) * 1, None, "int32"),
    ("C31", (512,) * 1, None, "int32"),
    ("C32", (513,) * 1, None, "int32"),
    ("C33", (), 2147483665, "int64"),
    ("C34", (8192,) * 8, 55296, "int32"),
    ("C35", (1024,) * 64, 55296, "int32"),
]


CASES = [
    dict(index=c[0], params=dict(lengths=c[1], prefix=c[2], dtype=c[3]))
    for c in POSITION_CASES
]
VERSIONS = ["v0", "v1", "v2"]


def make_inputs(case):
    params = case["params"]
    lengths, prefix, dtype = (
        params["lengths"],
        params["prefix"],
        params["dtype"],
    )
    tensor_dtype = getattr(torch, dtype)
    prefixes = [] if prefix is None else [prefix] * len(lengths)
    return (
        torch.tensor(prefixes, dtype=tensor_dtype, device=cfg.device),
        torch.tensor(lengths, dtype=tensor_dtype, device=cfg.device),
        sum(lengths),
    )


def reference(case):
    params = case["params"]
    extend_lengths = params["lengths"]
    prefix_length = params["prefix"] or 0
    pieces = [
        torch.arange(prefix_length, prefix_length + length, dtype=torch.int64)
        for length in extend_lengths
    ]
    return (
        torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.int64),
        torch.tensor(
            [
                sum(extend_lengths[:request_idx])
                for request_idx in range(len(extend_lengths))
            ],
            dtype=torch.int32,
        ),
    )


def reference_tensors(prefix, lengths, total):
    sizes = lengths.cpu().tolist()
    prefixes = (
        prefix.cpu().tolist()
        if prefix.numel() == len(sizes)
        else [0] * len(sizes)
    )
    positions = [
        prefix_length + token_offset
        for prefix_length, extend_length in zip(prefixes, sizes)
        for token_offset in range(extend_length)
    ]
    return (
        torch.tensor(positions, dtype=torch.int64),
        torch.tensor(
            [sum(sizes[:request_idx]) for request_idx in range(len(sizes))],
            dtype=torch.int32,
        ),
    )


def call(version, args):
    if version == "golden":
        implementation = triton_baseline
        if reference_mode_enabled():
            implementation = get_candidate(
                "compute_position_triton", reference=implementation
            )
        return implementation(*args)
    previous = os.environ.get("GET_FLAGGEMS_VERSION")
    os.environ["GET_FLAGGEMS_VERSION"] = version
    try:
        return get_candidate(
            "compute_position_triton", reference=reference_tensors
        )(*args)
    finally:
        if previous is None:
            os.environ.pop("GET_FLAGGEMS_VERSION", None)
        else:
            os.environ["GET_FLAGGEMS_VERSION"] = previous


@pytest.mark.compute_position_triton
@pytest.mark.parametrize("version", ["golden"] + VERSIONS)
@pytest.mark.parametrize("case", CASES, ids=[case["index"] for case in CASES])
def test_compute_position_triton_cases(case, version):
    expected = reference(case)
    actual = call(version, make_inputs(case))
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), target, atol=0, rtol=0)


@pytest.mark.compute_position_triton
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "shape",
    [*workload.SHAPES, *workload.MORE_SHAPES],
    ids=["C36", "C37", "C38", "C39", "C40"],
)
def test_compute_position_triton_native_workload(shape, version):
    if flaggems_sglang.vendor_name == "enflame":
        # enflame device sampling rejects a CPU generator; draw on CPU then move.
        generator = create_generator("cpu", seed=7)
        num_requests, max_length = shape
        seq_lens = torch.randint(
            1,
            max_length + 1,
            (num_requests,),
            dtype=torch.int32,
            device=generator.device,
            generator=generator,
        ).to(cfg.device)
        prefix = torch.randint(
            0,
            4096,
            (num_requests,),
            dtype=torch.int32,
            device=generator.device,
            generator=generator,
        ).to(cfg.device)
        args = (prefix, seq_lens, int(seq_lens.sum()))
    else:
        args = workload.build_case(shape, torch.int32, cfg.device)
    expected = reference_tensors(*args)
    for actual, target in zip(call(version, args), expected):
        torch.testing.assert_close(actual.cpu(), target, atol=0, rtol=0)


@pytest.mark.compute_position_triton
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("layout", ["contiguous", "stride2", "mixed_dtype"])
@pytest.mark.parametrize("n", [3, 65, 513, 2049])
def test_compute_position_triton_fresh_inputs(version, layout, n):
    """Reuse compiled shapes with different values, strides, and pointers."""
    import flaggems_sglang

    for seed in (17, 29):
        g = torch.Generator().manual_seed(seed)
        length = torch.randint(0, 17, (n,), generator=g, dtype=torch.int64)
        prefix = torch.randint(
            2**31, 2**31 + 1000, (n,), generator=g, dtype=torch.int64
        )
        total = int(length.sum())
        expected = torch.cat(
            [
                torch.arange(int(p), int(p + size), dtype=torch.int64)
                for p, size in zip(prefix, length)
            ]
        )
        starts = (torch.cumsum(length, 0) - length).to(torch.int32)
        inputs = []
        for k, data in enumerate((prefix, length)):
            dt = (
                torch.int32
                if layout == "mixed_dtype" and k == 1
                else torch.int64
            )
            stride = 2 if layout == "stride2" else 1
            storage = torch.full(
                (n * stride + 1,), -23, dtype=dt, device=flaggems_sglang.device
            )
            tensor = storage[1::stride][:n]
            tensor.copy_(data.to(dt))
            inputs.append(tensor)
        actual = call(version, (*inputs, total))
        torch.testing.assert_close(actual[0].cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(actual[1].cpu(), starts, atol=0, rtol=0)
        for a, e in zip(inputs, (prefix, length)):
            torch.testing.assert_close(
                a.cpu().to(torch.int64), e, atol=0, rtol=0
            )


@pytest.mark.compute_position_triton
@pytest.mark.parametrize(
    "sizes,prefixes",
    [((7,), (2**31 - 2,)), ((0, 7, 6), (0, 2**31 - 2, -3))],
    ids=["single-request-overflow", "small-batch-zero-and-overflow"],
)
def test_compute_position_triton_short_batch_integer_boundary(sizes, prefixes):
    lengths = torch.tensor(sizes, dtype=torch.int32, device=cfg.device)
    storage = torch.empty(
        (len(sizes), 2), dtype=torch.int32, device=cfg.device
    )
    prefix = storage[:, 0]
    prefix.copy_(torch.tensor(prefixes, dtype=torch.int32))
    args = (prefix, lengths, sum(sizes))
    expected = reference_tensors(*args)
    for version in ("golden", "v2"):
        for result, target in zip(call(version, args), expected):
            torch.testing.assert_close(result.cpu(), target, atol=0, rtol=0)


@pytest.mark.compute_position_triton
def test_compute_position_triton_invalid_version(monkeypatch):
    import flaggems_sglang

    args = make_inputs(next(case for case in CASES if case["index"] == "C01"))
    call("v0", args)
    if reference_mode_enabled() or flaggems_sglang.vendor_name not in (
        "hygon",
        "ascend",
    ):
        pytest.skip("Version validation belongs to Hygon/Ascend dispatch")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "invalid")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        flaggems_sglang.compute_position_triton(*args)


@pytest.mark.compute_position_triton
@pytest.mark.parametrize("version", VERSIONS)
def test_compute_position_triton_int64_carry(version):
    import flaggems_sglang

    prefixes = [-3, 2**32 - 2, 2**40 + 1, 2**63 - 32]
    lengths = [8, 9, 17, 16]
    args = (
        torch.tensor(
            prefixes, dtype=torch.int64, device=flaggems_sglang.device
        ),
        torch.tensor(
            lengths, dtype=torch.int64, device=flaggems_sglang.device
        ),
        sum(lengths),
    )
    expected = torch.cat(
        [
            torch.tensor([p + i for i in range(n)], dtype=torch.int64)
            for p, n in zip(prefixes, lengths)
        ]
    )
    actual = call(version, args)
    torch.testing.assert_close(actual[0].cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(
        actual[1].cpu(),
        torch.tensor([0, 8, 17, 34], dtype=torch.int32),
        atol=0,
        rtol=0,
    )

    for i, (p, size) in enumerate(zip(prefixes, lengths)):
        single_args = (args[0][i : i + 1], args[1][i : i + 1], size)
        single_result = call(version, single_args)
        target = torch.tensor([p + j for j in range(size)], dtype=torch.int64)
        torch.testing.assert_close(
            single_result[0].cpu(), target, atol=0, rtol=0
        )
        torch.testing.assert_close(
            single_result[1].cpu(),
            torch.zeros(1, dtype=torch.int32),
            atol=0,
            rtol=0,
        )


@pytest.mark.compute_position_triton
@pytest.mark.parametrize("version", VERSIONS)
def test_compute_position_triton_int32_output_overflow(version):
    import flaggems_sglang

    prefixes = [2**31 - 48, 17]
    lengths = [4095, 4097]
    args = (
        torch.tensor(
            prefixes, dtype=torch.int32, device=flaggems_sglang.device
        ),
        torch.tensor(
            lengths, dtype=torch.int32, device=flaggems_sglang.device
        ),
        sum(lengths),
    )
    expected = torch.cat(
        [
            torch.arange(p, p + n, dtype=torch.int64)
            for p, n in zip(prefixes, lengths)
        ]
    )
    actual = call(version, args)
    torch.testing.assert_close(actual[0].cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(
        actual[1].cpu(),
        torch.tensor([0, 4095], dtype=torch.int32),
        atol=0,
        rtol=0,
    )

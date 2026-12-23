# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.get_last_loc_triton_safe import (
    get_last_loc_triton_safe as triton_baseline,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate

torch_reference = get_reference("get_last_loc_triton_safe")


def _case(
    case_code,
    batch_size,
    num_rows,
    num_columns,
    dtype,
    index_dtype,
    padding,
    pattern,
):
    return dict(
        id=case_code,
        batch_size=batch_size,
        num_rows=num_rows,
        num_columns=num_columns,
        dtype=dtype,
        index_dtype=index_dtype,
        padding=padding,
        pattern=pattern,
    )


# (case, batch, rows, columns, prefix dtype, request dtype, padding, pattern)
# C01-C20 cover empty inputs, boundary batches, large batches, long context,
# mixed integer widths, padded rows and inactive requests. Every table also
# includes INT32_MIN/INT32_MAX; C15/C18 exercise three random seeds.
CASES = [
    _case(*shape)
    for shape in [
        ("C01", 0, 5, 1024, "int32", "int32", 7, "mixed"),
        ("C02", 0, 5, 1024, "int64", "int64", 7, "mixed"),
        ("C03", 3, 5, 1024, "int32", "int32", 7, "mixed"),
        ("C04", 3, 5, 1024, "int64", "int64", 7, "mixed"),
        ("C05", 255, 5, 1024, "int32", "int32", 7, "mixed"),
        ("C06", 256, 5, 1024, "int32", "int32", 7, "mixed"),
        ("C07", 257, 5, 1024, "int32", "int32", 7, "mixed"),
        ("C08", 255, 5, 1024, "int64", "int64", 7, "mixed"),
        ("C09", 256, 5, 1024, "int64", "int64", 7, "mixed"),
        ("C10", 257, 5, 1024, "int64", "int64", 7, "mixed"),
        ("C11", 4096, 2048, 256, "int32", "int32", 0, "mixed"),
        ("C12", 4096, 2048, 256, "int64", "int64", 0, "mixed"),
        ("C13", 16384, 2048, 256, "int32", "int32", 0, "mixed"),
        ("C14", 16384, 2048, 256, "int64", "int64", 0, "mixed"),
        ("C15", 65536, 2048, 256, "int32", "int32", 0, "mixed"),
        ("C16", 65536, 2048, 256, "int64", "int64", 0, "mixed"),
        ("C17", 129, 17, 131072, "int64", "int64", 3, "mixed"),
        ("C18", 513, 19, 257, "int64", "int32", 5, "mixed"),
        ("C19", 513, 19, 257, "int32", "int64", 5, "mixed"),
        ("C20", 257, 5, 63, "int64", "int64", 1, "nonpositive"),
    ]
]


def _make_inputs(case, device, seed=812):
    batch_size, num_rows, num_columns = (
        case["batch_size"],
        case["num_rows"],
        case["num_columns"],
    )
    generator = torch.Generator().manual_seed(seed)
    table = torch.randint(
        0,
        2147483647,
        (num_rows, num_columns + case["padding"]),
        generator=generator,
        dtype=torch.int32,
    )
    # Deliberate values beyond FP32's exact integer range and both sign limits.
    table[:, 0] = -2147483648
    table[:, num_columns - 1] = 2147483647
    request_indices = (
        torch.arange(batch_size, dtype=getattr(torch, case["index_dtype"]))
        * 17
        + 3
    ) % num_rows
    prefix_lengths = (
        torch.arange(batch_size, dtype=getattr(torch, case["dtype"])) * 127
    ) % num_columns + 1
    if case["pattern"] == "nonpositive":
        prefix_lengths[:] = -1
    else:
        prefix_lengths[::7] = 0
        prefix_lengths[1::7] = 1
        prefix_lengths[2::7] = num_columns
        prefix_lengths[3::7] = -3
    # The frozen Ascend Golden may touch an inactive negative offset before
    # applying its mask. Keep those addresses inside an aligned allocation.
    # All versions receive the same logical tensor and the same storage view.
    guard = 32
    storage = torch.empty(
        table.numel() + 2 * guard, dtype=torch.int32, device=device
    )
    device_table = storage[guard:-guard].view(table.shape)
    device_table.copy_(table)
    inputs = (
        device_table[:, :num_columns],
        request_indices.to(device),
        prefix_lengths.to(device),
    )
    valid = prefix_lengths > 0
    expected = torch.full((batch_size,), -1, dtype=prefix_lengths.dtype)
    expected[valid] = table[
        request_indices[valid].long(), prefix_lengths[valid].long() - 1
    ].to(prefix_lengths.dtype)
    return inputs, expected


def _check_output(output, expected, device):
    assert output.shape == expected.shape
    assert output.dtype == expected.dtype
    assert output.device.type == torch.device(device).type
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize(
    "case,seed",
    [
        pytest.param(case, seed, id=f"{case['id']}-seed{seed}")
        for case in CASES
        for seed in (
            (812, 37, 2026) if case["id"] in ("C15", "C18") else (812,)
        )
    ],
)
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_get_last_loc(case, seed, version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    args, expected = _make_inputs(case, flaggems_sglang.device, seed)
    before = [argument.clone() for argument in args]
    actual = get_candidate(
        "get_last_loc_triton_safe", reference=torch_reference
    )(*args)
    _check_output(actual, expected, flaggems_sglang.device)
    _check_output(torch_reference(*args), expected, flaggems_sglang.device)
    _check_output(triton_baseline(*args), expected, flaggems_sglang.device)
    for argument, saved_argument in zip(args, before):
        torch.testing.assert_close(argument, saved_argument, rtol=0, atol=0)


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_C21_reuse_inputs(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = next(item for item in CASES if item["id"] == "C10")
    (table, request_indices, prefix_lengths), _ = _make_inputs(
        case, flaggems_sglang.device
    )
    get_candidate("get_last_loc_triton_safe", reference=torch_reference)(
        table, request_indices, prefix_lengths
    )
    prefix_lengths.fill_(case["num_columns"])
    request_indices.fill_(1)
    expected = torch.full(
        (case["batch_size"],), 2147483647, dtype=prefix_lengths.dtype
    )
    if flaggems_sglang.device == "cuda":
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            result = get_candidate(
                "get_last_loc_triton_safe", reference=torch_reference
            )(table, request_indices, prefix_lengths)
        graph.replay()
        _check_output(result, expected, flaggems_sglang.device)
        prefix_lengths.zero_()
        graph.replay()
        _check_output(
            result, torch.full_like(expected, -1), flaggems_sglang.device
        )
    else:
        _check_output(
            get_candidate(
                "get_last_loc_triton_safe", reference=torch_reference
            )(table, request_indices, prefix_lengths),
            expected,
            flaggems_sglang.device,
        )
        prefix_lengths.zero_()
        _check_output(
            get_candidate(
                "get_last_loc_triton_safe", reference=torch_reference
            )(table, request_indices, prefix_lengths),
            torch.full_like(expected, -1),
            flaggems_sglang.device,
        )


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_C22_masked_invalid_request(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    table = torch.zeros(
        (2, 4), dtype=torch.int32, device=flaggems_sglang.device
    )
    request_indices = torch.full(
        (3,), 2147483647, dtype=torch.int64, device=flaggems_sglang.device
    )
    prefix_lengths = torch.tensor(
        [-1, 0, -2147483649], dtype=torch.int64, device=flaggems_sglang.device
    )
    _check_output(
        get_candidate("get_last_loc_triton_safe", reference=torch_reference)(
            table, request_indices, prefix_lengths
        ),
        torch.full((3,), -1, dtype=torch.int64),
        flaggems_sglang.device,
    )


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_C23_wide_table_stride(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    table = torch.empty_strided(
        (2, 4),
        (2**31 + 16, 1),
        dtype=torch.int32,
        device=flaggems_sglang.device,
    )
    table[0].fill_(-2147483648)
    table[1].fill_(2147483647)
    request_indices = torch.tensor(
        [0, 1, 1], dtype=torch.int64, device=flaggems_sglang.device
    )
    prefix_lengths = torch.tensor(
        [1, 4, 0], dtype=torch.int64, device=flaggems_sglang.device
    )
    expected = torch.tensor([-2147483648, 2147483647, -1], dtype=torch.int64)
    _check_output(
        get_candidate("get_last_loc_triton_safe", reference=torch_reference)(
            table, request_indices, prefix_lengths
        ),
        expected,
        flaggems_sglang.device,
    )


@pytest.mark.get_last_loc_triton_safe
def test_C24_invalid_version(monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "invalid")
    args, _ = _make_inputs(CASES[2], flaggems_sglang.device)
    if flaggems_sglang.vendor_name not in ("hygon", "ascend"):
        pytest.skip("Version selection belongs to vendor implementations")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        get_candidate("get_last_loc_triton_safe", reference=torch_reference)(
            *args
        )


@pytest.mark.get_last_loc_triton_safe
def test_C25_backend_registration():
    prefix = "flaggems_sglang."
    tier = (
        "runtime.backend._" + flaggems_sglang.vendor_name + ".ops"
        if flaggems_sglang.vendor_name in ("hygon", "ascend")
        else "ops"
    )
    assert flaggems_sglang.get_op("get_last_loc_triton_safe").__module__ == (
        prefix + tier + ".get_last_loc_triton_safe"
    )
    assert (
        torch_reference.__module__
        == prefix + "reference.get_last_loc_triton_safe"
    )


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize(
    "case_id", [pytest.param("C18", id="C26"), pytest.param("C19", id="C27")]
)
def test_generic_fallback(case_id, monkeypatch):
    from flaggems_sglang.ops.get_last_loc_triton_safe import (
        get_last_loc_triton_safe,
    )

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    case = next(item for item in CASES if item["id"] == case_id)
    args, expected = _make_inputs(case, flaggems_sglang.device)
    _check_output(
        get_last_loc_triton_safe(*args), expected, flaggems_sglang.device
    )


@pytest.mark.get_last_loc_triton_safe
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_known_locations(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_sglang.device
    table = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32, device=device
    )
    request_indices = torch.tensor(
        [1, 0, 1, 0], dtype=torch.int64, device=device
    )
    prefix_lengths = torch.tensor(
        [3, 0, 1, -2], dtype=torch.int64, device=device
    )
    expected = torch.tensor([22, -1, 20, -1], dtype=torch.int64)
    candidate = get_candidate(
        "get_last_loc_triton_safe", reference=torch_reference
    )
    for implementation in (torch_reference, triton_baseline, candidate):
        _check_output(
            implementation(table, request_indices, prefix_lengths),
            expected,
            device,
        )


@pytest.mark.get_last_loc_triton_safe
def test_torch_reference_inactive_indices():
    device = flaggems_sglang.device
    table = torch.tensor([[7]], dtype=torch.int32, device=device)
    request_indices = torch.tensor(
        [2**40, -(2**40)], dtype=torch.int64, device=device
    )
    prefix_lengths = torch.tensor(
        [0, -(2**40)], dtype=torch.int64, device=device
    )
    _check_output(
        torch_reference(table, request_indices, prefix_lengths),
        torch.tensor([-1, -1]),
        device,
    )

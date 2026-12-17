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
from flaggems_sglang.ops.prepare_decode_metadata import (
    prepare_decode_metadata as triton_baseline,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)

reference = get_reference("prepare_decode_metadata")
VERSIONS = ("v0", "v1", "v2")
PARAMETERS = (
    "B",
    "width",
    "kpool",
    "page_size",
    "topk",
    "dtype",
    "real",
    "mode",
    "padding",
    "real_extra",
    "lengths",
)

# P02, P03, P04, P07, P08, P10, P11 also run in the benchmark.
# P01, P05, P06, P09, P12 and C01-C32 cover correctness only.
# C29-C32 use community batch/context sizes; the rest cover the contract.
CASE_CONFIGS = [
    ("P01", 8, 131072, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("P02", 8, 131072, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("P03", 64, 32768, 1, 64, 2048, "int64", False, "full", 0, 0, None),
    ("P04", 64, 32768, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("P05", 128, 4096, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("P06", 128, 4096, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("P07", 128, 131072, 1, 64, 2048, "int64", False, "full", 0, 0, None),
    ("P08", 128, 131072, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("P09", 256, 4096, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("P10", 256, 4096, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("P11", 256, 131072, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("P12", 513, 65, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C01", 0, 64, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C02", 0, 64, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C03", 1, 63, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C04", 1, 63, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C05", 1, 131072, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C06", 1, 131072, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C07", 3, 64, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C08", 3, 64, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C09", 3, 65, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C10", 3, 65, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C11", 3, 1023, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C12", 3, 1023, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C13", 3, 1025, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C14", 3, 1025, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    (
        "C15",
        5,
        4096,
        1,
        64,
        2048,
        "int32",
        False,
        "mixed",
        0,
        0,
        (2047, 2048, 2049, 2050, 2051),
    ),
    (
        "C16",
        5,
        4096,
        4,
        64,
        2048,
        "int64",
        True,
        "mixed",
        0,
        0,
        (2047, 2048, 2049, 2050, 2051),
    ),
    (
        "C17",
        7,
        65,
        1,
        64,
        2048,
        "int32",
        False,
        "mixed",
        0,
        0,
        (0, 1, 63, 64, 65, 17, 33),
    ),
    (
        "C18",
        7,
        65,
        4,
        64,
        2048,
        "int64",
        True,
        "mixed",
        0,
        0,
        (0, 1, 63, 64, 65, 17, 33),
    ),
    ("C19", 31, 1024, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C20", 31, 1024, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C21", 32, 1024, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C22", 32, 1024, 4, 64, 2048, "int64", True, "mixed", 0, 0, None),
    ("C23", 513, 65, 1, 64, 2048, "int32", False, "mixed", 0, 0, None),
    ("C24", 1, 1, 1, 1, 2048, "int64", True, "full", 0, 0, None),
    ("C25", 4, 2048, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("C26", 16, 8192, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("C27", 3, 1031, 3, 16, 2048, "int64", True, "mixed", 7, 3, None),
    ("C28", 33, 8193, 4, 128, 2048, "int64", True, "mixed", 5, 3, None),
    ("C29", 8, 4096, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("C30", 1, 4096, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("C31", 16, 4096, 4, 64, 2048, "int64", True, "full", 0, 0, None),
    ("C32", 64, 4096, 4, 64, 2048, "int64", True, "full", 0, 0, None),
]

CASES = [
    {
        "index": shape[0],
        "params": {
            key: value
            for key, value in zip(PARAMETERS, shape[1:])
            if value is not None
        },
    }
    for shape in CASE_CONFIGS
]


def make_inputs(case):
    params = case["params"]
    batch_size = params["B"]
    table_width = params["width"]
    row_padding = params.get("padding", 0)
    index_dtype = getattr(torch, params["dtype"])
    device = flaggems_sglang.device
    # Nonidentity request rows and repeated requests exercise indirection.
    request_pool_size = max(batch_size + 2, 3)
    table = (
        (
            torch.arange(
                request_pool_size * (table_width + row_padding),
                dtype=torch.int64,
            ).reshape(request_pool_size, table_width + row_padding)
            * 104729
        )
        % 10000019
    ).int()
    indices = (
        torch.arange(batch_size, dtype=index_dtype) * 7 + 1
    ) % request_pool_size
    lengths = params.get(
        "lengths",
        [
            (
                table_width
                if params.get("mode") == "full"
                else [0, 1, table_width][row_index % 3]
            )
            for row_index in range(batch_size)
        ],
    )

    def out(shape):
        return torch.full(shape, -99, dtype=torch.int32, device=device)

    args = [
        table.to(device)[:, :table_width],
        indices.to(device),
        torch.tensor(lengths, dtype=index_dtype, device=device),
    ]
    real_width = (table_width + params["page_size"] - 1) // params[
        "page_size"
    ] + params.get("real_extra", 0)
    output_kwargs = dict(
        cache_lens=out((batch_size,)),
        cu_lens=out((batch_size + 1,)),
        nsa_lens=out((batch_size,)),
        nsa_cu_lens=out((batch_size + 1,)),
        expanded_lens=out((batch_size,)),
        page_table=out((batch_size, table_width + row_padding))[
            :, :table_width
        ],
        real_page_table=(
            out((batch_size, real_width + row_padding))[:, :real_width]
            if params["real"]
            else None
        ),
        nsa_topk=params["topk"],
        kpool=params["kpool"],
        page_size=params["page_size"],
    )
    return args, output_kwargs, (table[:, :table_width], indices, lengths)


def outputs(output_kwargs):
    return [
        output_kwargs[name]
        for name in [
            "cache_lens",
            "cu_lens",
            "nsa_lens",
            "nsa_cu_lens",
            "expanded_lens",
            "page_table",
            "real_page_table",
        ]
        if output_kwargs[name] is not None
    ]


def cpu_reference(case, cpu_inputs, output_kwargs):
    table, indices, lengths = cpu_inputs
    params = case["params"]
    batch_size = params["B"]
    table_width = params["width"]
    if batch_size == 0:
        return [
            torch.full(values.shape, -99, dtype=torch.int32)
            for values in outputs(output_kwargs)
        ]
    lens = torch.tensor(lengths, dtype=torch.int32)
    history_lengths = lens // params["kpool"] * params["kpool"]
    nsa_lengths = (
        torch.minimum(history_lengths, torch.tensor(params["topk"]))
        + lens
        - history_lengths
        if params["kpool"] > 1
        else lens.clamp(max=params["topk"])
    )

    def cu(values):
        return torch.cat(
            (torch.zeros(1, dtype=torch.int32), values.cumsum(0).int())
        )

    token_table = torch.where(
        torch.arange(table_width)[None, :] < lens[:, None],
        table[indices.long()],
        0,
    )
    result = [lens, cu(lens), nsa_lengths, cu(nsa_lengths), lens, token_table]
    if params["real"]:
        real_table = torch.zeros(
            output_kwargs["real_page_table"].shape, dtype=torch.int32
        )
        sampled = token_table[:, :: params["page_size"]] // params["page_size"]
        real_table[:, : sampled.shape[1]] = sampled
        result.append(real_table)
    return result


def check(candidate, case):
    args, output_kwargs, cpu_inputs = make_inputs(case)
    output_addresses = [values.data_ptr() for values in outputs(output_kwargs)]
    for phase in range(3):
        if phase:
            # Replay with shorter requests must clear the old page-table tails.
            cpu_inputs = (
                cpu_inputs[0],
                cpu_inputs[1],
                [min(values, 1) for values in cpu_inputs[2]],
            )
            args[2].copy_(
                torch.tensor(
                    cpu_inputs[2], dtype=args[2].dtype, device=args[2].device
                )
            )
            if phase == 2:
                cpu_inputs = (
                    cpu_inputs[0],
                    (cpu_inputs[1] + 1) % cpu_inputs[0].shape[0],
                    cpu_inputs[2],
                )
                args[1].copy_(cpu_inputs[1].to(args[1].device))
        candidate(*args, **output_kwargs)
        for got, want in zip(
            outputs(output_kwargs),
            cpu_reference(case, cpu_inputs, output_kwargs),
        ):
            torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
        assert output_addresses == [
            values.data_ptr() for values in outputs(output_kwargs)
        ]
        for name in ["page_table", "real_page_table"]:
            view = output_kwargs[name]
            if view is not None and view._base is not None:
                tail = view._base[:, view.shape[1] :]
                torch.testing.assert_close(
                    tail.cpu(),
                    torch.full(tail.shape, -99, dtype=torch.int32),
                    rtol=0,
                    atol=0,
                )


pytestmark = pytest.mark.prepare_decode_metadata


@pytest.mark.parametrize(
    "case", CASES, ids=[case_config["index"] for case_config in CASES]
)
@pytest.mark.parametrize("version", VERSIONS)
def test_prepare_decode_metadata(case, version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    check(get_candidate("prepare_decode_metadata", reference=reference), case)
    check(reference, case)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "index_dtype,lens_dtype",
    [(torch.int32, torch.int64), (torch.int64, torch.int32)],
)
def test_mixed_index_dtypes(version, index_dtype, lens_dtype, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = next(
        case_config for case_config in CASES if case_config["index"] == "C27"
    )
    args, output_kwargs, cpu_inputs = make_inputs(case)
    args[1] = args[1].to(index_dtype)
    args[2] = args[2].to(lens_dtype)
    get_candidate("prepare_decode_metadata", reference=reference)(
        *args, **output_kwargs
    )
    for got, want in zip(
        outputs(output_kwargs), cpu_reference(case, cpu_inputs, output_kwargs)
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("page_size", [3, 64])
def test_full_int32_token_ids(version, page_size, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = dict(
        params=dict(
            B=3,
            width=257,
            kpool=3,
            page_size=page_size,
            topk=127,
            dtype="int64",
            real=True,
            mode="full",
        )
    )
    args, output_kwargs, cpu_inputs = make_inputs(case)
    table = torch.arange(cpu_inputs[0].numel(), dtype=torch.int64).reshape(
        cpu_inputs[0].shape
    )
    table = (2147483647 - table * 104729).int()
    args[0].copy_(table.to(args[0].device))
    cpu_inputs = (table, cpu_inputs[1], cpu_inputs[2])
    for implementation in (
        get_candidate("prepare_decode_metadata", reference=reference),
        reference,
    ):
        implementation(*args, **output_kwargs)
        for got, want in zip(
            outputs(output_kwargs),
            cpu_reference(case, cpu_inputs, output_kwargs),
        ):
            torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("version", VERSIONS)
def test_replay_graph(version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = next(
        case_config for case_config in CASES if case_config["index"] == "C29"
    )
    args, output_kwargs, cpu_inputs = make_inputs(case)
    device = torch.npu if args[0].device.type == "npu" else torch.cuda
    for _ in range(3):
        get_candidate("prepare_decode_metadata", reference=reference)(
            *args, **output_kwargs
        )
    device.synchronize()
    graph = (
        device.NPUGraph()
        if args[0].device.type == "npu"
        else device.CUDAGraph()
    )
    with device.graph(graph):
        get_candidate("prepare_decode_metadata", reference=reference)(
            *args, **output_kwargs
        )
    args[2].fill_(1)
    graph.replay()
    cpu_inputs = (cpu_inputs[0], cpu_inputs[1], [1] * len(cpu_inputs[2]))
    for got, want in zip(
        outputs(output_kwargs), cpu_reference(case, cpu_inputs, output_kwargs)
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "batch,width,page_size,real,padding,real_extra",
    [
        (128, 31, 3, True, 5, 3),
        (129, 64, 64, False, 5, 3),
        (135, 127, 16, True, 5, 3),
        (257, 128, 64, False, 5, 3),
        (257, 65, 3, True, 5, 3),
        (129, 4096, 64, True, 0, 0),
        (128, 65536, 64, True, 0, 0),
    ],
    ids=["C33", "C34", "C35", "C36", "C37", "C38", "C39"],
)
def test_grouped_rows(
    version, batch, width, page_size, real, padding, real_extra, monkeypatch
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = dict(
        params=dict(
            B=batch,
            width=width,
            page_size=page_size,
            real=real,
            kpool=3,
            topk=127,
            dtype="int64",
            mode="mixed",
            padding=padding,
            real_extra=real_extra,
        )
    )
    check(get_candidate("prepare_decode_metadata", reference=reference), case)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("real", [False, True])
def test_tile_boundary_transitions(version, real, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = dict(
        params=dict(
            B=8,
            width=8192,
            page_size=64,
            real=real,
            kpool=4,
            topk=2048,
            dtype="int64",
            lengths=(0, 1, 1023, 1024, 1025, 4096, 8191, 8192),
            padding=0,
            real_extra=0,
        )
    )
    check(get_candidate("prepare_decode_metadata", reference=reference), case)


def test_default_version(monkeypatch):
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    check(
        get_candidate("prepare_decode_metadata", reference=reference),
        next(
            case_config
            for case_config in CASES
            if case_config["index"] == "C07"
        ),
    )


def test_invalid_version(monkeypatch):
    if reference_mode_enabled() or flaggems_sglang.vendor_name not in (
        "hygon",
        "ascend",
    ):
        pytest.skip("Version validation belongs to Hygon/Ascend dispatch")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "typo")
    args, kwargs, _ = make_inputs(
        next(
            case_config
            for case_config in CASES
            if case_config["index"] == "C07"
        )
    )
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        get_candidate("prepare_decode_metadata", reference=reference)(
            *args, **kwargs
        )


@pytest.mark.parametrize(
    "case", CASES, ids=[case_config["index"] for case_config in CASES]
)
def test_triton_baseline(case):
    if flaggems_sglang.vendor_name == "enflame" and case["params"]["B"] != 0:
        pytest.skip(
            "shared triton baseline hardcodes CUDA/ROCm/NPU device types; "
            "GCU metadata tensors are rejected except for the zero-batch "
            "early return"
        )
    check(triton_baseline, case)

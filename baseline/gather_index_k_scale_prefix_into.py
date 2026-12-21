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

"""Shared workload and inputs for gather_index_k_scale_prefix_into."""

from types import SimpleNamespace

import torch

OP_NAME = "gather_index_k_scale_prefix_into"
DTYPES = [torch.uint8]
IS_INPLACE = True
MUTATED_INPUTS = ("k_out", "scale_out")

SHAPES = [
    # (case, length, slots, pool pages, output tail, index dtype, layout)
    ("G01", 15872, 16, 6145, 0, "int32", "shuffled"),
    ("G02", 16384, 16, 6145, 0, "int32", "shuffled"),
    ("G03", 31744, 16, 6145, 0, "int32", "shuffled"),
    ("G04", 31232, 16, 6145, 0, "int32", "shuffled"),
    ("G05", 69, 64, 2, 0, "int32", "shuffled"),
    ("G06", 17, 16, 4, 3, "int32", "shuffled"),
    ("G07", 0, 16, 2, 3, "int32", "shuffled"),
    ("G08", 63, 64, 3, 3, "int32", "shuffled"),
    ("G09", 1, 16, 3, 3, "int32", "shuffled"),
    ("G10", 1, 64, 3, 3, "int32", "shuffled"),
    ("G11", 4096, 16, 258, 3, "int32", "shuffled"),
    ("G12", 64, 64, 3, 3, "int32", "shuffled"),
    ("G13", 16, 16, 3, 3, "int32", "shuffled"),
    ("G14", 127, 64, 4, 3, "int32", "shuffled"),
    ("G15", 4096, 64, 66, 3, "int32", "shuffled"),
    ("G16", 128, 64, 4, 3, "int32", "shuffled"),
    ("G17", 31, 16, 4, 3, "int32", "shuffled"),
    ("G18", 65, 64, 4, 3, "int32", "shuffled"),
    ("G19", 0, 64, 2, 3, "int32", "shuffled"),
    ("G20", 32, 16, 4, 3, "int32", "shuffled"),
    ("G21", 33, 16, 5, 3, "int32", "shuffled"),
    ("G22", 15, 16, 3, 3, "int32", "shuffled"),
    ("G23", 129, 64, 5, 3, "int32", "shuffled"),
    ("G24", 65536, 16, 8192, 3, "int32", "shuffled"),
    ("G25", 131071, 64, 4096, 3, "int64", "shuffled"),
    ("G26", 16381, 16, 2048, 3, "int64", "repeated"),
    ("G27", 32768, 64, 1024, 0, "int32", "sequential"),
    ("G28", 511, 16, 40, 3, "int32", "unaligned"),
    ("G29", 8191, 24, 400, 3, "int64", "shuffled"),
]

# Large/representative cases kept for performance benchmarks; smaller/duplicate
# shapes remain in SHAPES for correctness tests only.
BENCHMARK_CASE_IDS = frozenset(
    {"G01", "G03", "G11", "G15", "G24", "G25", "G26", "G27", "G29"}
)
BENCHMARK_SHAPES = [
    shape for shape in SHAPES if shape[0] in BENCHMARK_CASE_IDS
]


def native():
    """Return SGLang's native implementation when available."""
    try:
        from sglang.srt.layers.attention.nsa.quant_k_cache import (
            gather_index_k_scale_prefix_into as op,
        )
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return op if callable(op) else None


def grid():
    return [
        {
            "case": case_code,
            "seq_len": seq_len,
            "slots_per_page": slots_per_page,
            "pool_pages": pool_pages,
            "output_tail": output_tail,
            "index_dtype": index_dtype,
            "layout": layout,
        }
        for (
            case_code,
            seq_len,
            slots_per_page,
            pool_pages,
            output_tail,
            index_dtype,
            layout,
        ) in BENCHMARK_SHAPES
    ]


def make_inputs(shape, device):
    (
        _,
        seq_len,
        slots_per_page,
        pool_pages,
        output_tail,
        index_dtype,
        layout,
    ) = shape
    key_data = torch.randint(
        256,
        (pool_pages, slots_per_page, 128),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(73),
    )
    scales = torch.arange(
        pool_pages * slots_per_page, dtype=torch.float32
    ).reshape(pool_pages, slots_per_page)
    scales = scales / 8 + 1
    buf = torch.cat(
        [
            key_data.flatten(1),
            scales.view(torch.uint8).reshape(pool_pages, -1),
        ],
        dim=1,
    )
    page_count = (seq_len + slots_per_page - 1) // slots_per_page
    if layout == "sequential":
        page_indices = torch.arange(page_count)
    elif layout == "repeated":
        page_indices = torch.arange(page_count) % 7
    else:
        page_indices = torch.randperm(
            pool_pages, generator=torch.Generator().manual_seed(91)
        )[:page_count]
    page_indices = page_indices.to(getattr(torch, index_dtype))
    k_out = torch.full((seq_len + output_tail, 128), 42, dtype=torch.uint8)
    scale_out = torch.full((seq_len + output_tail,), -7.0, dtype=torch.float32)
    expected_keys = k_out.clone()
    expected_scale = scale_out.clone()
    expected_keys[:seq_len] = key_data[page_indices.long()].reshape(-1, 128)[
        :seq_len
    ]
    expected_scale[:seq_len] = scales[page_indices.long()].flatten()[:seq_len]

    def to_device(tensor):
        if layout == "unaligned":
            storage = torch.empty(
                tensor.numel() + 1, dtype=tensor.dtype, device=device
            )
            view = storage[1:].reshape(tensor.shape)
            view.copy_(tensor)
            return view
        return tensor.to(device)

    # buf is reinterpreted as float32 and must be four-byte aligned.
    args = (
        SimpleNamespace(slots_per_page=slots_per_page),
        buf.to(device),
        to_device(page_indices),
        seq_len,
        to_device(k_out),
        to_device(scale_out),
    )
    return args, (expected_keys, expected_scale)


def build_case(shape, cur_dtype, device):
    args, _ = make_inputs(shape, device)
    pool, buf, page_indices, seq_len, k_out, scale_out = args
    return {
        "pool": pool,
        "buf": buf,
        "page_indices": page_indices,
        "seq_len": seq_len,
        "k_out": k_out,
        "scale_out": scale_out,
    }


def build_inputs(binding, dtype, device):
    shape = (
        binding["case"],
        binding["seq_len"],
        binding["slots_per_page"],
        binding["pool_pages"],
        binding["output_tail"],
        binding["index_dtype"],
        binding["layout"],
    )
    return (), build_case(shape, dtype, device)


def key_shape(binding):
    return [
        binding["seq_len"],
        binding["slots_per_page"],
        binding["pool_pages"],
        binding["index_dtype"],
        binding["layout"],
    ]


def config(binding, dtype):
    seq_len = binding["seq_len"]
    slots_per_page = binding["slots_per_page"]
    pool_pages = binding["pool_pages"]
    output_tail = binding["output_tail"]
    page_count = (seq_len + slots_per_page - 1) // slots_per_page
    return {
        "inputs": {
            "buf": {
                "shape": [pool_pages, slots_per_page * 132],
                "dtype": str(dtype),
            },
            "page_indices": {
                "shape": [page_count],
                "dtype": f"torch.{binding['index_dtype']}",
            },
            "k_out": {
                "shape": [seq_len + output_tail, 128],
                "dtype": str(dtype),
            },
            "scale_out": {
                "shape": [seq_len + output_tail],
                "dtype": "torch.float32",
            },
        },
        "outputs": {},
        "dims": {
            "seq_len": seq_len,
            "slots_per_page": slots_per_page,
            "pool_pages": pool_pages,
        },
    }


def call_golden(golden, pool, buf, page_indices, seq_len, k_out, scale_out):
    # CANN caps coreDim at 65535. Keep each split on a page boundary.
    if buf.device.type == "npu" and seq_len > 65535:
        slots_per_page = pool.slots_per_page
        chunk = (65535 // slots_per_page) * slots_per_page
        for start in range(0, seq_len, chunk):
            end = min(start + chunk, seq_len)
            golden(
                pool,
                buf,
                page_indices[start // slots_per_page :],
                end - start,
                k_out[start:end],
                scale_out[start:end],
            )
    else:
        golden(pool, buf, page_indices, seq_len, k_out, scale_out)

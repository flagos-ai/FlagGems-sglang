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


"""Request-token cache index assignment workload and shared inputs."""


from types import SimpleNamespace

import torch

OP_NAME = "write_cache_indices"
DTYPES = [torch.int64]
IS_INPLACE = True

# code, per-request prefix lengths, extend lengths, table dtype, row padding
# W01 is transferred from the SGLang page-interleave allocator test.
# W02-W03 retain observed GLM batch sizes; lengths are designed coverage.
SHAPES = [
    ("W01", (32, 0, 0), (48, 48, 16), "int32", 7),
    ("W02", (15872,), (8192,), "int32", 7),
    ("W03", (15872, 15872), (4096, 4096), "int32", 7),
    ("W04", (), (), "int32", 7),
    ("W05", (0,), (0,), "int32", 7),
    ("W06", (0,), (1,), "int32", 7),
    ("W07", (1,), (0,), "int32", 7),
    ("W08", (2, 0, 3), (1, 2, 0), "int32", 7),
    ("W09", (511,), (1,), "int32", 7),
    ("W10", (512,), (0,), "int32", 7),
    ("W11", (513,), (513,), "int32", 7),
    ("W12", (1,) * 32, (1,) * 32, "int32", 7),
    ("W13", (0,) * 128, (1,) * 128, "int32", 7),
    ("W14", (1,) * 256, (0,) * 256, "int32", 7),
    ("W15", (1, 0), (1, 3), "int64", 7),
    ("W16", (0,), (8192,), "int32", 7),
    ("W17", (65536,), (8192,), "int32", 7),
    ("W18", (0,) * 32, (4096,) * 32, "int32", 7),
    ("W19", (4096,) * 32, (128,) * 32, "int32", 7),
    (
        "W20",
        (0, 1, 511, 512, 513, 8192, 16384),
        (513, 512, 1, 0, 511, 17, 8192),
        "int64",
        7,
    ),
    ("W21", (127,) * 33, (129,) * 33, "int32", 7),
    ("W22", (1,) * 257, (3,) * 257, "int64", 7),
    ("W23", (8192,) * 8, (8192,) * 8, "int32", 0),
    ("W24", (0,) * 1024, (1,) * 1024, "int32", 7),
    (
        "W25",
        tuple((request * 37) % 1025 for request in range(128)),
        tuple(1 + (request * 7) % 17 for request in range(128)),
        "int32",
        7,
    ),
]

# Large/representative cases kept for performance benchmarks; empty and small
# boundary shapes (e.g., W04 B=0) remain in SHAPES for correctness tests only.
BENCHMARK_CASE_IDS = frozenset(
    {
        "W02",
        "W03",
        "W14",
        "W17",
        "W18",
        "W19",
        "W20",
        "W22",
        "W23",
        "W24",
        "W25",
    }
)
BENCHMARK_SHAPES = [
    shape for shape in SHAPES if shape[0] in BENCHMARK_CASE_IDS
]


def native():
    """Return SGLang's native implementation when available."""
    try:
        from sglang.srt.mem_cache.allocator import write_cache_indices as op
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return op if callable(op) else None


def grid():
    return [
        {
            "case": code,
            "prefixes": prefixes,
            "extensions": extensions,
            "dtype": dtype,
            "padding": padding,
        }
        for (code, prefixes, extensions, dtype, padding) in BENCHMARK_SHAPES
    ]


def make_inputs(shape, device):
    code, prefixes, extensions, dtype, padding = shape
    batch_size = len(prefixes)
    lengths = [
        prefix + extension for prefix, extension in zip(prefixes, extensions)
    ]
    width = max([1] + lengths) + padding
    table = torch.full(
        (batch_size + 3, width),
        -123,
        dtype=getattr(torch, dtype),
        device=device,
    )
    rows = torch.arange(batch_size - 1, -1, -1, dtype=torch.int64) + 1
    prefix_cpu = torch.tensor(prefixes, dtype=torch.int64)
    extend_cpu = torch.tensor(extensions, dtype=torch.int64)
    seq_cpu = torch.tensor(lengths, dtype=torch.int64)
    # Nonzero offsets exercise pointer alignment; the long dtype case uses
    # >2^31 values.
    value_base = 2**32 if dtype == "int64" else 1000
    prefix_tensors = [
        (
            torch.arange(length + 1, dtype=torch.int64, device=device)
            + value_base
            + row * 100000
        )[1:]
        for row, length in enumerate(prefixes)
    ]
    cache = (
        torch.arange(sum(extensions) + 1, dtype=torch.int64, device=device)
        + value_base
        + 900000
    )[1:]
    expected = table.cpu().clone()
    start = 0
    for request, row in enumerate(rows.tolist()):
        prefix = prefixes[request]
        extend = extensions[request]
        expected[row, :prefix] = (
            prefix_tensors[request].cpu().to(expected.dtype)
        )
        expected[row, prefix : prefix + extend] = (
            cache[start : start + extend].cpu().to(expected.dtype)
        )
        start += extend
    pool = SimpleNamespace(req_to_token=table, device=table.device)
    return (
        cache,
        rows.to(device),
        rows,
        prefix_cpu.to(device),
        prefix_cpu,
        seq_cpu.to(device),
        seq_cpu,
        extend_cpu.to(device),
        extend_cpu,
        prefix_tensors,
        pool,
    ), expected


def build_case(shape, cur_dtype, device):
    args, _ = make_inputs(shape, device)
    return args[:-1], {"req_to_token_pool": args[-1]}


def build_inputs(binding, dtype, device):
    shape = (
        binding["case"],
        binding["prefixes"],
        binding["extensions"],
        binding["dtype"],
        binding["padding"],
    )
    return build_case(shape, dtype, device)


def key_shape(binding):
    return [len(binding["prefixes"]), sum(binding["extensions"])]


def config(binding, dtype):
    batch_size = len(binding["prefixes"])
    return {
        "inputs": {
            "batch": {"shape": [batch_size], "dtype": "torch.int64"},
        },
        "outputs": {},
        "dims": {
            "batch": batch_size,
            "extend_tokens": sum(binding["extensions"]),
        },
    }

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

"""Shape catalog and workload helpers for fused add and RMSNorm."""

import torch

OP_NAME = "triton_add_rmsnorm_"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = (0, 1)
EPS = 1e-6

# SGLang norm benchmark shapes and operator contract boundaries.
# (case code, rows, width, input dtype, weight dtype)
CASES = [
    ("C001", 512, 6144, "bfloat16", "bfloat16"),
    ("C002", 64, 5120, "bfloat16", "bfloat16"),
    ("C003", 8192, 7168, "bfloat16", "bfloat16"),
    ("C004", 8, 4096, "bfloat16", "bfloat16"),
    ("C005", 2, 1024, "bfloat16", "bfloat16"),
    ("C006", 1, 4096, "bfloat16", "bfloat16"),
    ("C007", 1024, 4096, "bfloat16", "bfloat16"),
    ("C008", 1024, 7168, "bfloat16", "bfloat16"),
    ("C009", 512, 1536, "bfloat16", "bfloat16"),
    ("C010", 64, 6144, "bfloat16", "bfloat16"),
    ("C011", 128, 4096, "bfloat16", "bfloat16"),
    ("C012", 2048, 4096, "bfloat16", "bfloat16"),
    ("C013", 16, 6144, "bfloat16", "bfloat16"),
    ("C014", 1, 5120, "bfloat16", "bfloat16"),
    ("C015", 2, 7168, "bfloat16", "bfloat16"),
    ("C016", 1, 7168, "bfloat16", "bfloat16"),
    ("C017", 8, 7168, "bfloat16", "bfloat16"),
    ("C018", 128, 6144, "bfloat16", "bfloat16"),
    ("C019", 4, 8192, "bfloat16", "bfloat16"),
    ("C020", 1, 1536, "bfloat16", "bfloat16"),
    ("C021", 16, 1536, "bfloat16", "bfloat16"),
    ("C022", 4, 7168, "bfloat16", "bfloat16"),
    ("C023", 16, 8192, "bfloat16", "bfloat16"),
    ("C024", 8, 1536, "bfloat16", "bfloat16"),
    ("C025", 8192, 2048, "bfloat16", "bfloat16"),
    ("C026", 4096, 4096, "bfloat16", "bfloat16"),
    ("C027", 2, 5120, "bfloat16", "bfloat16"),
    ("C028", 8, 5120, "bfloat16", "bfloat16"),
    ("C029", 2, 8192, "bfloat16", "bfloat16"),
    ("C030", 32, 5120, "bfloat16", "bfloat16"),
    ("C031", 2048, 1536, "bfloat16", "bfloat16"),
    ("C032", 4096, 5120, "bfloat16", "bfloat16"),
    ("C033", 256, 1024, "bfloat16", "bfloat16"),
    ("C034", 2, 4096, "bfloat16", "bfloat16"),
    ("C035", 2048, 5120, "bfloat16", "bfloat16"),
    ("C036", 8192, 3072, "bfloat16", "bfloat16"),
    ("C037", 256, 1536, "bfloat16", "bfloat16"),
    ("C038", 64, 4096, "bfloat16", "bfloat16"),
    ("C039", 128, 3072, "bfloat16", "bfloat16"),
    ("C040", 512, 1024, "bfloat16", "bfloat16"),
    ("C041", 1, 1024, "bfloat16", "bfloat16"),
    ("C042", 64, 8192, "bfloat16", "bfloat16"),
    ("C043", 32, 1024, "bfloat16", "bfloat16"),
    ("C044", 1024, 2048, "bfloat16", "bfloat16"),
    ("C045", 1024, 8192, "bfloat16", "bfloat16"),
    ("C046", 32, 3072, "bfloat16", "bfloat16"),
    ("C047", 32, 8192, "bfloat16", "bfloat16"),
    ("C048", 1024, 6144, "bfloat16", "bfloat16"),
    ("C049", 128, 1536, "bfloat16", "bfloat16"),
    ("C050", 2048, 1024, "bfloat16", "bfloat16"),
    ("C051", 2048, 8192, "bfloat16", "bfloat16"),
    ("C052", 1024, 1536, "bfloat16", "bfloat16"),
    ("C053", 128, 7168, "bfloat16", "bfloat16"),
    ("C054", 2, 1536, "bfloat16", "bfloat16"),
    ("C055", 1024, 3072, "bfloat16", "bfloat16"),
    ("C056", 128, 8192, "bfloat16", "bfloat16"),
    ("C057", 8192, 5120, "bfloat16", "bfloat16"),
    ("C058", 512, 5120, "bfloat16", "bfloat16"),
    ("C059", 8192, 1536, "bfloat16", "bfloat16"),
    ("C060", 16, 5120, "bfloat16", "bfloat16"),
    ("C061", 8, 3072, "bfloat16", "bfloat16"),
    ("C062", 8192, 6144, "bfloat16", "bfloat16"),
    ("C063", 256, 8192, "bfloat16", "bfloat16"),
    ("C064", 4096, 2048, "bfloat16", "bfloat16"),
    ("C065", 4096, 6144, "bfloat16", "bfloat16"),
    ("C066", 256, 6144, "bfloat16", "bfloat16"),
    ("C067", 4, 3072, "bfloat16", "bfloat16"),
    ("C068", 16, 4096, "bfloat16", "bfloat16"),
    ("C069", 32, 6144, "bfloat16", "bfloat16"),
    ("C070", 4096, 7168, "bfloat16", "bfloat16"),
    ("C071", 128, 1024, "bfloat16", "bfloat16"),
    ("C072", 2048, 7168, "bfloat16", "bfloat16"),
    ("C073", 1024, 1024, "bfloat16", "bfloat16"),
    ("C074", 8, 6144, "bfloat16", "bfloat16"),
    ("C075", 64, 1536, "bfloat16", "bfloat16"),
    ("C076", 8, 2048, "bfloat16", "bfloat16"),
    ("C077", 2048, 3072, "bfloat16", "bfloat16"),
    ("C078", 1, 8192, "bfloat16", "bfloat16"),
    ("C079", 4, 1024, "bfloat16", "bfloat16"),
    ("C080", 32, 7168, "bfloat16", "bfloat16"),
    ("C081", 8192, 1024, "bfloat16", "bfloat16"),
    ("C082", 4, 2048, "bfloat16", "bfloat16"),
    ("C083", 8, 1024, "bfloat16", "bfloat16"),
    ("C084", 8, 8192, "bfloat16", "bfloat16"),
    ("C085", 256, 2048, "bfloat16", "bfloat16"),
    ("C086", 512, 3072, "bfloat16", "bfloat16"),
    ("C087", 64, 1024, "bfloat16", "bfloat16"),
    ("C088", 2048, 2048, "bfloat16", "bfloat16"),
    ("C089", 4096, 1536, "bfloat16", "bfloat16"),
    ("C090", 2, 3072, "bfloat16", "bfloat16"),
    ("C091", 16, 3072, "bfloat16", "bfloat16"),
    ("C092", 64, 3072, "bfloat16", "bfloat16"),
    ("C093", 4, 6144, "bfloat16", "bfloat16"),
    ("C094", 8192, 4096, "bfloat16", "bfloat16"),
    ("C095", 4096, 8192, "bfloat16", "bfloat16"),
    ("C096", 256, 4096, "bfloat16", "bfloat16"),
    ("C097", 4096, 1024, "bfloat16", "bfloat16"),
    ("C098", 64, 7168, "bfloat16", "bfloat16"),
    ("C099", 32, 4096, "bfloat16", "bfloat16"),
    ("C100", 16, 7168, "bfloat16", "bfloat16"),
    ("C101", 256, 5120, "bfloat16", "bfloat16"),
    ("C102", 16, 1024, "bfloat16", "bfloat16"),
    ("C103", 512, 7168, "bfloat16", "bfloat16"),
    ("C104", 4, 4096, "bfloat16", "bfloat16"),
    ("C105", 128, 2048, "bfloat16", "bfloat16"),
    ("C106", 32, 2048, "bfloat16", "bfloat16"),
    ("C107", 1024, 5120, "bfloat16", "bfloat16"),
    ("C108", 2048, 6144, "bfloat16", "bfloat16"),
    ("C109", 1, 6144, "bfloat16", "bfloat16"),
    ("C110", 4096, 3072, "bfloat16", "bfloat16"),
    ("C111", 64, 2048, "bfloat16", "bfloat16"),
    ("C112", 8192, 8192, "bfloat16", "bfloat16"),
    ("C113", 2, 6144, "bfloat16", "bfloat16"),
    ("C114", 128, 5120, "bfloat16", "bfloat16"),
    ("C115", 2, 2048, "bfloat16", "bfloat16"),
    ("C116", 512, 4096, "bfloat16", "bfloat16"),
    ("C117", 32, 1536, "bfloat16", "bfloat16"),
    ("C118", 1, 2048, "bfloat16", "bfloat16"),
    ("C119", 256, 3072, "bfloat16", "bfloat16"),
    ("C120", 4, 5120, "bfloat16", "bfloat16"),
    ("C121", 4, 1536, "bfloat16", "bfloat16"),
    ("C122", 1, 3072, "bfloat16", "bfloat16"),
    ("C123", 16, 512, "bfloat16", "bfloat16"),
    ("C124", 256, 7168, "bfloat16", "bfloat16"),
    ("C125", 16, 2048, "bfloat16", "bfloat16"),
    ("C126", 32, 512, "bfloat16", "bfloat16"),
    ("C127", 512, 8192, "bfloat16", "bfloat16"),
    ("C128", 512, 2048, "bfloat16", "bfloat16"),
    ("C129", 1, 1, "float16", "float32"),
    ("C130", 1, 8192, "float16", "float32"),
    ("C131", 3, 1537, "bfloat16", "float16"),
    ("C132", 3, 513, "float16", "float32"),
    ("C133", 0, 128, "float16", "float32"),
    ("C134", 1, 8191, "float16", "float32"),
    ("C135", 3, 129, "float16", "float32"),
    ("C136", 3, 2049, "float16", "float32"),
    ("C137", 3, 127, "float16", "float32"),
]

# Pruned large bfloat16 shapes kept for performance benchmarks; M<=256,
# redundant intermediate widths, and float16 boundary shapes stay in CASES
# for correctness tests only.
BENCHMARK_CASE_IDS = frozenset(
    {
        "C058",
        "C001",
        "C127",
        "C073",
        "C007",
        "C045",
        "C050",
        "C026",
        "C095",
        "C081",
        "C003",
        "C112",
    }
)
BENCHMARK_CASES = [case for case in CASES if case[0] in BENCHMARK_CASE_IDS]
SHAPES = BENCHMARK_CASES


def native():
    """Return SGLang's native implementation when available."""
    try:
        from sglang.srt.layers.layernorm import fused_add_rmsnorm as op
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return op if callable(op) else None


def grid():
    return [
        {
            "case": case_code,
            "row_count": row_count,
            "hidden_size": hidden_size,
            "dtype": dtype,
            "weight_dtype": weight_dtype,
        }
        for (
            case_code,
            row_count,
            hidden_size,
            dtype,
            weight_dtype,
        ) in BENCHMARK_CASES
    ]


def build_case(shape, cur_dtype, device):
    _, row_count, hidden_size, _, weight_dtype = shape
    return (
        torch.zeros((row_count, hidden_size), device=device, dtype=cur_dtype),
        torch.zeros((row_count, hidden_size), device=device, dtype=cur_dtype),
        torch.ones(
            (hidden_size,), device=device, dtype=getattr(torch, weight_dtype)
        ),
        EPS,
    )


def build_inputs(binding, dtype, device):
    shape = (
        binding["case"],
        binding["row_count"],
        binding["hidden_size"],
        binding["dtype"],
        binding["weight_dtype"],
    )
    return build_case(shape, dtype, device), {}


def key_shape(binding):
    return [binding["row_count"], binding["hidden_size"]]


def config(binding, dtype):
    rows, hidden = binding["row_count"], binding["hidden_size"]
    dt = str(dtype)
    wdt = f"torch.{binding['weight_dtype']}"
    return {
        "inputs": {
            "x": {"shape": [rows, hidden], "dtype": dt},
            "residual": {"shape": [rows, hidden], "dtype": dt},
            "weight": {"shape": [hidden], "dtype": wdt},
        },
        "outputs": {},
        "dims": {"row_count": rows, "hidden_size": hidden},
    }

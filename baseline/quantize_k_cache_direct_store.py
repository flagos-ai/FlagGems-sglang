# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared workload and inputs for quantize_k_cache_direct_store."""

import torch

OP_NAME = "quantize_k_cache_direct_store"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = (0,)

# case, tokens, input rank, location dtype, padded/scattered storage, zero group
CASES = (
    ("Q01", 1, 3, "int64", False, False),
    ("Q02", 64, 3, "int64", False, False),
    ("Q03", 100, 3, "int64", False, False),
    ("Q04", 640, 3, "int64", False, False),
    ("Q05", 4096, 3, "int64", False, False),
    ("Q06", 8192, 3, "int64", False, False),
    ("Q07", 16384, 3, "int64", False, False),
    ("Q08", 32768, 3, "int64", False, False),
    ("Q09", 65536, 3, "int64", False, False),
    ("Q10", 131072, 3, "int64", False, False),
    ("Q11", 0, 2, "int32", False, False),
    ("Q12", 1, 2, "int32", True, False),
    ("Q13", 7, 2, "int32", True, False),
    ("Q14", 31, 2, "int32", False, False),
    ("Q15", 32, 2, "int32", False, False),
    ("Q16", 127, 2, "int32", False, False),
    ("Q17", 128, 2, "int32", False, False),
    ("Q18", 129, 2, "int32", True, False),
    ("Q19", 512, 2, "int32", True, False),
    ("Q20", 1, 2, "int32", True, True),
)

# Large representative SGLang community cases for performance benchmarks;
# empty, 1-token, 2D/padded, and small boundary shapes remain in CASES for
# correctness tests only.
BENCHMARK_CASES = (
    ("P01", 4096, 3, "int64", False, False),
    ("P02", 8192, 3, "int64", False, False),
    ("P03", 16384, 3, "int64", False, False),
    ("P04", 32768, 3, "int64", False, False),
    ("P05", 65536, 3, "int64", False, False),
    ("P06", 131072, 3, "int64", False, False),
)
SHAPES = list(BENCHMARK_CASES)

FILL_BYTE = 0xA5


def storage_rows(token_count, scattered):
    return 2 * token_count + 3 if scattered else token_count + 1


def native():
    return None


def grid():
    return [
        {
            "case": case_code,
            "tokens": token_count,
            "input_rank": input_rank,
            "loc_dtype": loc_dtype,
            "scattered": scattered,
            "zero_group": zero_group,
        }
        for (
            case_code,
            token_count,
            input_rank,
            loc_dtype,
            scattered,
            zero_group,
        ) in BENCHMARK_CASES
    ]


def build_inputs(case, device):
    _, token_count, input_rank, loc_dtype, scattered, zero_group = case
    cache_row_count = storage_rows(token_count, scattered)
    key_dtype = torch.bfloat16
    key_backing = torch.empty(
        (token_count, 544 if scattered else 512), dtype=key_dtype
    )
    k_nope = key_backing[:, :512]
    generator = torch.Generator().manual_seed(347)
    # Changing the scale across groups and tokens exposes scale-offset errors.
    groups = k_nope.unflatten(1, (4, 128))
    samples = torch.randn((token_count, 4, 128), generator=generator).clamp_(
        -3, 3
    )
    samples.mul_(torch.tensor([0.03125, 0.25, 1.0, 4.0])[None, :, None])
    groups.copy_(samples)
    if zero_group:
        groups[:, 1].zero_()
    key_backing = key_backing.to(device)
    k_nope = key_backing[:, :512]
    k_rope = torch.empty((token_count, 0), device=device, dtype=key_dtype)
    if input_rank == 3:
        k_nope, k_rope = k_nope.unsqueeze(1), k_rope.unsqueeze(1)
    if scattered:
        cache_locations = (
            2 * torch.randperm(token_count, generator=generator) + 1
        )
    else:
        cache_locations = torch.arange(token_count)
    cache_locations = cache_locations.to(
        device=device, dtype=getattr(torch, loc_dtype)
    )
    byte_width = 544 if scattered else 528
    cache_storage = torch.full(
        (cache_row_count, 1, byte_width),
        FILL_BYTE,
        device=device,
        dtype=torch.uint8,
    )
    offset = 4 if scattered else 0
    cache = cache_storage[..., offset : offset + 528]
    return cache, cache_locations, k_nope, k_rope, cache_storage


def build_case(shape, cur_dtype, device):
    cache, loc, k_nope, k_rope, _ = build_inputs(shape, device)
    return cache, loc, k_nope, k_rope


def key_shape(binding):
    return [binding["tokens"], binding["input_rank"], binding["loc_dtype"]]


def config(binding, dtype):
    token_count = binding["tokens"]
    input_rank = binding["input_rank"]
    scattered = binding["scattered"]
    key_prefix = (token_count, 1) if input_rank == 3 else (token_count,)
    return {
        "inputs": {
            "kv_buffer": {
                "shape": [storage_rows(token_count, scattered), 1, 528],
                "dtype": "torch.uint8",
            },
            "loc": {
                "shape": [token_count],
                "dtype": f"torch.{binding['loc_dtype']}",
            },
            "k_nope": {"shape": [*key_prefix, 512], "dtype": str(dtype)},
            "k_rope": {"shape": [*key_prefix, 0], "dtype": str(dtype)},
        },
        "outputs": {},
        "dims": {"tokens": token_count, "input_rank": input_rank},
    }

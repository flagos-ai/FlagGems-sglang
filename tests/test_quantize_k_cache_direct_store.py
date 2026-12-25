# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare the initial and optimized Triton implementations with PyTorch."""

import pytest
import torch

import flaggems_sglang
from baseline.quantize_k_cache_direct_store import (
    CASES,
    FILL_BYTE,
    build_inputs,
)
from flaggems_sglang.ops.quantize_k_cache_direct_store import (
    quantize_k_cache_direct_store as triton_baseline,
)
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)

OP_NAME = "quantize_k_cache_direct_store"
TORCH_REFERENCE = get_reference(OP_NAME)
pytestmark = pytest.mark.quantize_k_cache_direct_store


def _check_quantized_rows(actual_cache, torch_cache, cache_locations):
    actual_rows = actual_cache[:, 0].index_select(0, cache_locations)
    expected_rows = torch_cache[:, 0].index_select(0, cache_locations)
    actual_scales = actual_rows[:, 512:].contiguous().view(torch.float32)
    expected_scales = expected_rows[:, 512:].contiguous().view(torch.float32)
    torch.testing.assert_close(
        actual_scales, expected_scales, rtol=1e-6, atol=0
    )

    # Zero scales decode to zero. The optimized path must still preserve the
    # physical bytes of the initial Triton kernel.
    nonzero_groups = expected_scales != 0
    actual_values = (
        actual_rows[:, :512]
        .reshape(-1, 4, 128)[nonzero_groups]
        .view(torch.float8_e4m3fn)
        .float()
    )
    expected_values = (
        expected_rows[:, :512]
        .reshape(-1, 4, 128)[nonzero_groups]
        .view(torch.float8_e4m3fn)
        .float()
    )
    # A reciprocal rounding difference can move an FP8 midpoint one bin.
    torch.testing.assert_close(
        actual_values, expected_values, rtol=0.125, atol=2**-9
    )

    untouched_slots = torch.ones(actual_cache.shape[0], dtype=torch.bool)
    untouched_slots[cache_locations] = False
    assert actual_cache[untouched_slots].eq(FILL_BYTE).all()


def _run_initial_store(cache, locations, keys_nope, keys_rope):
    # GCU caps grid.x at 65535; split long token ranges.
    if flaggems_sglang.vendor_name == "enflame" and locations.numel() > 65535:
        token_count = locations.numel()
        for start in range(0, token_count, 65535):
            end = min(start + 65535, token_count)
            triton_baseline(
                cache,
                locations[start:end],
                keys_nope[start:end],
                keys_rope[start:end],
            )
        return None
    return triton_baseline(cache, locations, keys_nope, keys_rope)


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_quantize_k_cache_direct_store(case, monkeypatch):
    cache, locations, keys_nope, keys_rope, cache_storage = build_inputs(
        case, flaggems_sglang.device
    )
    operator_args = (cache, locations, keys_nope, keys_rope)
    cache_locations = locations.cpu().long()

    def run_and_read(implementation):
        cache_storage.fill_(FILL_BYTE)
        assert implementation(*operator_args) is None
        actual_storage = cache_storage.cpu()
        if case[4]:
            assert actual_storage[..., :4].eq(FILL_BYTE).all()
            assert actual_storage[..., 532:].eq(FILL_BYTE).all()
        return cache.cpu()

    expected_cache = run_and_read(TORCH_REFERENCE)
    initial_cache = run_and_read(_run_initial_store)
    _check_quantized_rows(initial_cache, expected_cache, cache_locations)

    versions = (None,) if reference_mode_enabled() else ("v0", "v1", "v2")
    candidate = get_candidate(OP_NAME, reference=TORCH_REFERENCE)
    for version in versions:
        if version is not None:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        actual_cache = run_and_read(candidate)
        _check_quantized_rows(actual_cache, expected_cache, cache_locations)
        expected_bytes = expected_cache if version is None else initial_cache
        torch.testing.assert_close(
            actual_cache, expected_bytes, rtol=0, atol=0
        )

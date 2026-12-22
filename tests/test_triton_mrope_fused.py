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

"""Correctness test for triton_mrope_fused using a pure-torch reference.

The reference implementation is self-contained (no SGLang dependency) and
follows the spec from kernel-comp-baseline/problems/rope/mrope_fused.
"""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg


def mrope_fused_ref(*args, **kwargs):
    # Resolved per call: get_reference() touches the runtime device, which
    # must not happen at import/collection time.
    return get_reference("triton_mrope_fused")(*args, **kwargs)


# ---------------------------------------------------------------------------
# Test cases (from kernel-comp-baseline/problems/rope/mrope_fused/cases.py)
# ---------------------------------------------------------------------------

CORRECTNESS_CASES = [
    # (num_tokens, n_qh, n_kh, head_size, rotary_dim, mrope_section, max_pos)
    (1, 4, 1, 64, 64, [8, 12, 12], 4096),
    (37, 8, 2, 128, 128, [16, 24, 24], 4096),
    (129, 16, 2, 128, 64, [8, 12, 12], 4096),
]

BENCH_CASES = [
    (t, 8, 2, 128, 128, [16, 24, 24], 4096) for t in (1, 128, 2048, 8192)
]

ALL_CASES = CORRECTNESS_CASES + BENCH_CASES

CASE_IDS = [f"T{c[0]}_qh{c[1]}_kh{c[2]}_hd{c[3]}_rd{c[4]}" for c in ALL_CASES]


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ALL_CASES, ids=CASE_IDS)
@pytest.mark.triton_mrope_fused
def test_triton_mrope_fused(case):
    num_tokens, n_qh, n_kh, head_size, rotary_dim, mrope_section, max_pos = (
        case
    )
    device = cfg.device
    dtype = torch.bfloat16
    seed = 42

    g = create_generator(device, seed=seed)
    # enflame device RNG rejects a CPU generator; draw on CPU then move.
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else device
    q = torch.randn(
        num_tokens, n_qh * head_size, generator=g, device=src, dtype=dtype
    )
    k = torch.randn(
        num_tokens, n_kh * head_size, generator=g, device=src, dtype=dtype
    )
    cos_sin_cache = torch.randn(
        max_pos, rotary_dim, generator=g, device=src, dtype=dtype
    )
    positions = torch.randint(
        0,
        max_pos,
        (3, num_tokens),
        generator=g,
        device=src,
        dtype=torch.int64,
    )
    if src != device:
        q = q.to(device)
        k = k.to(device)
        cos_sin_cache = cos_sin_cache.to(device)
        positions = positions.to(device)

    # Reference (pure torch)
    q_ref, k_ref = mrope_fused_ref(
        q,
        k,
        cos_sin_cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
    )

    # Operator under test
    candidate = get_candidate("triton_mrope_fused", reference=mrope_fused_ref)
    q_out, k_out = candidate(
        q,
        k,
        cos_sin_cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
    )

    atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(q_out, q_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_out, k_ref, atol=atol, rtol=rtol)

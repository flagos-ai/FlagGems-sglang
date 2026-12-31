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

"""Correctness tests for triton_mrope_fused (SGLang v0.5.18 interface).

Covers contiguous/interleaved/GLM axis selection, NeoX and adjacent even/odd
pairing, in-place write-back (return None, storage preserved), partial-rotary
tail preservation, row-padded Q/K/cache views and ``positions[:, :N]`` views.
The pure-torch reference is self-contained (no SGLang dependency).
"""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.utils.rng_utils import create_generator

from . import conftest as cfg

_TOLERANCES = {
    torch.float32: dict(atol=1e-4, rtol=1e-4),
    torch.bfloat16: dict(atol=1.5e-2, rtol=1.5e-2),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
}


def mrope_fused_ref(*args, **kwargs):
    # Resolved per call: get_reference() touches the runtime device, which
    # must not happen at import/collection time.
    return get_reference("triton_mrope_fused")(*args, **kwargs)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

_BASE_SHAPE = dict(
    n_qh=6,
    n_kh=2,
    head_size=256,
    rotary_dim=64,
    mrope_section=[11, 11, 10],
    max_pos=4096,
)


def _case(name, **overrides):
    case = dict(
        name=name,
        tokens=17,
        dtype=torch.bfloat16,
        interleaved=False,
        glm=False,
        neox=True,
        axis_map=None,
        equal_axes=False,
        q_pad=0,
        k_pad=0,
        cache_pad=0,
        pos_pad=0,
        **_BASE_SHAPE,
    )
    case.update(overrides)
    return case


CORRECTNESS_CASES = [
    _case("noninterleaved_neox_bf16", tokens=1, axis_map=None),
    _case(
        "noninterleaved_non_neox_bf16",
        tokens=13,
        neox=False,
        axis_map="dummy",
    ),
    _case("interleaved_neox_bf16", tokens=17, interleaved=True),
    _case(
        "interleaved_non_neox_bf16",
        tokens=9,
        interleaved=True,
        neox=False,
    ),
    _case(
        "glm_neox_bf16",
        tokens=11,
        interleaved=True,
        glm=True,
        axis_map="custom",
    ),
    _case(
        "glm_non_neox_bf16",
        tokens=7,
        interleaved=True,
        glm=True,
        neox=False,
        axis_map="custom",
    ),
    _case(
        "equal_axes_interleaved_bf16",
        tokens=17,
        interleaved=True,
        equal_axes=True,
    ),
    _case(
        "strided_interleaved_neox_bf16",
        tokens=13,
        interleaved=True,
        q_pad=16,
        k_pad=8,
        cache_pad=4,
        pos_pad=5,
    ),
    _case(
        "strided_noninterleaved_non_neox_bf16",
        tokens=13,
        neox=False,
        q_pad=7,
        k_pad=5,
        cache_pad=3,
        pos_pad=2,
    ),
    _case(
        "interleaved_neox_fp16",
        tokens=17,
        dtype=torch.float16,
        interleaved=True,
    ),
    _case(
        "noninterleaved_neox_fp32",
        tokens=17,
        dtype=torch.float32,
    ),
]

CASE_IDS = [case["name"] for case in CORRECTNESS_CASES]


# ---------------------------------------------------------------------------
# Input construction
# ---------------------------------------------------------------------------


def _randn(shape, dtype, g, src, device):
    value = torch.randn(*shape, generator=g, device=src, dtype=dtype)
    return value.to(device) if src != device else value


def _positions(case, g, src, device):
    tokens = case["tokens"]
    pos_pad = case["pos_pad"]
    width = tokens + pos_pad
    max_pos = case["max_pos"]
    if case["equal_axes"]:
        p = torch.randint(
            0,
            max_pos,
            (width,),
            generator=g,
            device=src,
            dtype=torch.int64,
        )
        full = torch.stack([p, p, p], dim=0)
    else:
        quarter = max_pos // 4
        t = torch.randint(
            0,
            quarter,
            (width,),
            generator=g,
            device=src,
            dtype=torch.int64,
        )
        h = torch.randint(
            quarter,
            2 * quarter,
            (width,),
            generator=g,
            device=src,
            dtype=torch.int64,
        )
        w = torch.randint(
            2 * quarter,
            3 * quarter,
            (width,),
            generator=g,
            device=src,
            dtype=torch.int64,
        )
        full = torch.stack([t, h, w], dim=0)
    if src != device:
        full = full.to(device)
    # Row-major slice: row stride is the padded width, token stride is 1.
    return full[:, :tokens]


def _axis_map(kind, half_rd, device):
    if kind == "custom":
        # Not the plain %3 pattern so a naive interleaved kernel mismatches.
        values = [(i + 1) % 3 for i in range(half_rd)]
        return torch.tensor(values, dtype=torch.int32).to(device)
    if kind == "dummy":
        return torch.zeros(1, dtype=torch.int32).to(device)
    return None


def _check_tails_unchanged(before_view, after_view, n_h, head_size, rd):
    before = before_view.view(before_view.shape[0], n_h, head_size)[..., rd:]
    after = after_view.view(after_view.shape[0], n_h, head_size)[..., rd:]
    assert torch.equal(after, before)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CORRECTNESS_CASES, ids=CASE_IDS)
@pytest.mark.triton_mrope_fused
def test_triton_mrope_fused(case):
    device = cfg.device
    dtype = case["dtype"]
    tokens = case["tokens"]
    n_qh, n_kh = case["n_qh"], case["n_kh"]
    head_size, rotary_dim = case["head_size"], case["rotary_dim"]
    mrope_section = case["mrope_section"]
    max_pos = case["max_pos"]
    interleaved = case["interleaved"]
    glm = case["glm"]
    neox = case["neox"]

    g = create_generator(device, seed=42)
    # enflame device RNG rejects a CPU generator; draw on CPU then move.
    src = "cpu" if flaggems_sglang.vendor_name == "enflame" else device
    q_width = n_qh * head_size
    k_width = n_kh * head_size

    q_buf_ref = _randn(
        (tokens, q_width + case["q_pad"]), dtype, g, src, device
    )
    k_buf_ref = _randn(
        (tokens, k_width + case["k_pad"]), dtype, g, src, device
    )
    q_buf_cand = q_buf_ref.clone()
    k_buf_cand = k_buf_ref.clone()
    q_before = q_buf_cand.clone()
    k_before = k_buf_cand.clone()

    q_ref = q_buf_ref[:, :q_width]
    k_ref = k_buf_ref[:, :k_width]
    q_cand = q_buf_cand[:, :q_width]
    k_cand = k_buf_cand[:, :k_width]
    # Independent views of the candidate's storage, to observe in-place writes.
    q_alias = q_buf_cand[:, :q_width]
    k_alias = k_buf_cand[:, :k_width]

    cache_buf = _randn(
        (max_pos, rotary_dim + case["cache_pad"]), dtype, g, src, device
    )
    cos_sin_cache = cache_buf[:, :rotary_dim]
    positions = _positions(case, g, src, device)
    axis_map = _axis_map(case["axis_map"], rotary_dim // 2, device)

    # Reference (pure torch).
    ret_ref = mrope_fused_ref(
        q_ref,
        k_ref,
        cos_sin_cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
        interleaved,
        glm,
        neox,
        axis_map,
    )
    assert ret_ref is None

    # Operator under test: SGLang's 11 positional arguments.
    candidate = get_candidate("triton_mrope_fused", reference=mrope_fused_ref)
    q_ptr_before = q_cand.data_ptr()
    k_ptr_before = k_cand.data_ptr()
    ret = candidate(
        q_cand,
        k_cand,
        cos_sin_cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
        interleaved,
        glm,
        neox,
        axis_map,
    )

    assert ret is None
    assert q_cand.data_ptr() == q_ptr_before
    assert k_cand.data_ptr() == k_ptr_before

    tol = _TOLERANCES[dtype]
    torch.testing.assert_close(
        q_alias, q_ref, atol=tol["atol"], rtol=tol["rtol"]
    )
    torch.testing.assert_close(
        k_alias, k_ref, atol=tol["atol"], rtol=tol["rtol"]
    )

    # Partial-rotary tail and row padding must be left untouched.
    q_before_view = q_before[:, :q_width]
    k_before_view = k_before[:, :k_width]
    _check_tails_unchanged(q_before_view, q_alias, n_qh, head_size, rotary_dim)
    _check_tails_unchanged(k_before_view, k_alias, n_kh, head_size, rotary_dim)
    if case["q_pad"]:
        assert torch.equal(q_buf_cand[:, q_width:], q_before[:, q_width:])
    if case["k_pad"]:
        assert torch.equal(k_buf_cand[:, k_width:], k_before[:, k_width:])

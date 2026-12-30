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
from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import (
    get_candidate,
    reference_mode_enabled,
)

OP_NAME = "commit_kda_replayssm_spec_all_layers"
pytestmark = [pytest.mark.commit_kda_replayssm_spec_all_layers]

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
    a = actual.to(torch.float32) if actual.dtype.is_floating_point else actual
    b = (
        expected.to(torch.float32)
        if expected.dtype.is_floating_point
        else expected
    )
    torch.testing.assert_close(a, b, **tol)


# B, layers, slots, H, HV, K, V, ring size, raw V dtype, accepted lengths.
_CASES = {
    "M01": (1, 34, 2, 8, 8, 128, 128, 16, torch.bfloat16, [4]),
    "M04": (16, 1, 17, 8, 8, 128, 128, 16, torch.bfloat16, [2] * 16),
    "M06": (1, 69, 2, 12, 12, 128, 128, 16, torch.bfloat16, [3]),
    "D01": (
        11,
        34,
        12,
        32,
        32,
        128,
        128,
        16,
        torch.bfloat16,
        [1, 3, 6] * 3 + [1, 3],
    ),
    "D11": (
        8,
        34,
        9,
        8,
        8,
        128,
        128,
        16,
        torch.bfloat16,
        [1, 3, 6, 2, 1, 5, 6, 4],
    ),
    "N04": (4, 1, 5, 4, 16, 128, 128, 16, torch.bfloat16, [1, 2, 3, 4]),
    "G01": (1, 2, 3, 1, 1, 32, 32, 2, torch.float32, [2]),
    "S01": (3, 3, 6, 4, 4, 64, 64, 16, torch.bfloat16, [0, 8, 16]),
    "S02": (3, 2, 5, 2, 8, 128, 128, 16, torch.bfloat16, [0, 8, 16]),
    "S03": (3, 4, 7, 3, 6, 96, 80, 16, torch.bfloat16, [0, 8, 16]),
    "S08": (1, 2, 4, 2, 2, 128, 128, 16, torch.bfloat16, [4]),
    "S14": (8, 1, 9, 2, 8, 128, 128, 16, torch.float32, [4] * 8),
    "S15": (4, 1, 5, 3, 6, 96, 80, 16, torch.float32, [3, 3, 3, 3]),
    "S18": (3, 1, 4, 4, 4, 64, 64, 16, torch.float32, [6, 6, 6]),
    "S20": (
        8,
        1,
        9,
        32,
        32,
        128,
        128,
        16,
        torch.float32,
        [3, 2, 3, 1, 4, 1, 2, 3],
    ),
    "A04": (1, 1, 2, 8, 8, 128, 128, 6, torch.bfloat16, [6]),
    "A05": (1, 1, 2, 8, 8, 128, 128, 6, torch.bfloat16, [6]),
    "A07": (3, 1, 4, 2, 2, 7, 8, 3, torch.bfloat16, [2, 1, 0]),
    "A09": (2, 1, 9, 12, 12, 128, 128, 4, torch.bfloat16, [1, 4]),
    "A10": (2, 1, 9, 24, 24, 128, 128, 4, torch.bfloat16, [1, 4]),
    "D03": (3, 2, 7, 2, 8, 128, 128, 16, torch.bfloat16, [1, 3, 16]),
    "D05": (3, 2, 7, 4, 4, 64, 64, 16, torch.bfloat16, [0, 0, 0]),
    "D06": (3, 2, 7, 4, 4, 64, 64, 16, torch.bfloat16, [1, 2, 4]),
    "D07": (2, 2, 16, 2, 4, 32, 24, 16, torch.bfloat16, [1, 2]),
    "D08": (2, 2, 5, 2, 4, 128, 128, 16, torch.bfloat16, [1, 4]),
    "D09": (3, 2, 7, 4, 4, 64, 64, 16, torch.bfloat16, [1, 3, 4]),
    "D10": (3, 3, 6, 2, 4, 128, 96, 16, torch.bfloat16, [2, 1, 4]),
    "R04": (
        11,
        34,
        12,
        32,
        32,
        128,
        128,
        16,
        torch.bfloat16,
        [0, 1, 5, 8, 9, 15, 16, 8, 16, 7, 2],
    ),
    "R06": (3, 2, 4, 4, 4, 128, 128, 16, torch.bfloat16, [15, 9, 1]),
    "R07": (2, 2, 5, 1, 2, 129, 35, 7, torch.bfloat16, [2, 5]),
}

_ROUNDS = {"A09": ([1, 4], [4, 2], [2, 1]), "A10": ([1, 4], [4, 2], [2, 1])}
_LAST_PADDED = {"S01", "S02", "S03"}
_SLOTS = {
    "A07": [2, 1, -1],
    "A09": [1, 5],
    "A10": [1, 5],
    "D05": [0, 2, 4],
    "D06": [-1, -1, -1],
    "D07": [0, 8],
    "D08": [1, 3],
    "D10": [0, 4, 2],
    "R04": [*range(1, 11), -1],
    "R06": [1, 0, 3],
    "R07": [3, 1],
}
_TRACKING = {
    "G01": ([2], [0]),
    "S02": ([2, 3, 4], [-1, 7, 1]),
    "D03": ([4, 5, 6], [0, 0, 15]),
    "D05": ([1, 3, 5], [0, 0, 0]),
    "D06": ([1, 3, 5], [0, 0, 0]),
    "D07": ([2, 10], [0, 1]),
    "D09": ([4, -1, 6], [2, 0, 3]),
    "R07": ([0, 4], [0, 2]),
}
_SEED = {
    "S08": 36821,
    "A04": 61566,
    "A05": 61566,
    "A07": 83,
    "A09": 51136,
    "A10": 51136,
}
_SOFTPLUS_GATE = {"S08", "S18"}
_FULL_SCALE_STATE = {"S01", "S02", "S03"}
_RAWK_DTYPE = {"R07": torch.float16}
_RAWK_SCALE = {"A04": 1e-6, "A05": 0.0}
_NO_KERNEL_NORM = {"D08"}
_REJECTED_SUFFIX = {"R04"}
_STRIDED_METADATA = {"D07", "R06"}
_STRIDED_CACHE = {"D10"}
_NULL_BLOCK = {"R06": 0}
_SINGLE_CALL = [cid for cid in _CASES if cid not in _ROUNDS]


def _state_slots(case_id):
    if case_id in _LAST_PADDED:
        return [*range(1, _CASES[case_id][0]), -1]
    return _SLOTS.get(case_id, list(range(1, _CASES[case_id][0] + 1)))


def _metadata(values, device, strided):
    if strided:
        buffer = torch.zeros(2 * len(values), dtype=torch.int32, device=device)
        buffer[::2].copy_(torch.tensor(values, dtype=torch.int32))
        return buffer[::2]
    return torch.tensor(values, dtype=torch.int32, device=device)


def _smoke(device):
    gen = torch.Generator().manual_seed(27)
    shape = (2, 3, 1, 2, 32)
    checkpoint = torch.randn((2, 3, 1, 32, 32), generator=gen) * 0.1
    rawk = torch.randn(shape, generator=gen)
    rawv = torch.randn(shape, generator=gen) * 0.1
    gate = -0.2 * torch.rand(shape, generator=gen)
    beta = 0.2 + 0.3 * torch.rand(shape[:-1], generator=gen)
    return dict(
        checkpoint_state=checkpoint.to(device),
        rawv_cache=rawv.to(device),
        rawk_cache=rawk.to(device),
        g_cache=gate.to(device),
        beta_cache=beta.to(device),
        ssm_state_indices=_metadata([1], device, False),
        accept_lens=_metadata([2], device, False),
        mamba_track_indices=_metadata([2], device, False),
        mamba_steps_to_track=_metadata([0], device, False),
    )


def _inputs(case_id, round_index=0, checkpoint=None, poison=None):
    """Build deterministic inputs for one core case."""
    if case_id == "G01":
        return _smoke(flaggems_sglang.device)
    device = flaggems_sglang.device
    _, layers, slots, h, hv, k, v, ring, dtype, accepted = _CASES[case_id]
    if case_id in _ROUNDS:
        accepted = _ROUNDS[case_id][round_index]
    state_slots = _state_slots(case_id)
    strided = case_id in _STRIDED_METADATA
    null_block_id = _NULL_BLOCK.get(case_id, -1)
    if poison is None:
        poison = case_id in _REJECTED_SUFFIX
    g = torch.Generator(device=device).manual_seed(
        _SEED.get(case_id, 0) + round_index
    )

    def randn(shape, dt=torch.float32):
        if case_id in _STRIDED_CACHE:
            backing = torch.randn(
                (shape[0] * 2, shape[1] * 2, *shape[2:]),
                generator=g,
                device=device,
                dtype=dt,
            )
            return backing[::2, ::2]
        return torch.randn(shape, generator=g, device=device, dtype=dt)

    if checkpoint is None:
        checkpoint = randn((layers, slots, hv, v, k))
        if case_id not in _FULL_SCALE_STATE:
            checkpoint.mul_(0.1)
    rawv = randn((layers, slots, hv, ring, v), dtype)
    rawk = randn((layers, slots, h, ring, k), _RAWK_DTYPE.get(case_id, dtype))
    gate = randn((layers, slots, hv, ring, k))
    if case_id in _SOFTPLUS_GATE:
        gate.copy_(-torch.nn.functional.softplus(gate))
    else:
        gate.sigmoid_().mul_(-5.0)
    beta = randn((layers, slots, hv, ring)).sigmoid_()
    if case_id in _RAWK_SCALE:
        rawk.mul_(_RAWK_SCALE[case_id])
    if case_id == "D08":
        norm = rawk.float().square().sum(-1, keepdim=True).add_(1e-6).rsqrt_()
        rawk.copy_(rawk.float() * norm)

    if poison:
        for slot, length in zip(state_slots, accepted):
            if slot > null_block_id:
                for tensor in (rawv, rawk, gate, beta):
                    tensor[:, slot, :, length:] = float("nan")

    kwargs = dict(
        checkpoint_state=checkpoint,
        rawv_cache=rawv,
        rawk_cache=rawk,
        g_cache=gate,
        beta_cache=beta,
        ssm_state_indices=_metadata(state_slots, device, strided),
        accept_lens=_metadata(accepted, device, strided),
        use_qk_l2norm_in_kernel=case_id not in _NO_KERNEL_NORM,
    )
    if case_id in _TRACKING:
        targets, steps = _TRACKING[case_id]
        kwargs["mamba_track_indices"] = _metadata(targets, device, strided)
        kwargs["mamba_steps_to_track"] = _metadata(steps, device, strided)
    if case_id in _NULL_BLOCK:
        kwargs["null_block_id"] = null_block_id
    return kwargs


def _copy(state):
    """Preserve state layout and guard unused backing elements with NaNs."""
    size = state.untyped_storage().nbytes() // state.element_size()
    if (
        state.is_contiguous()
        and state.storage_offset() == 0
        and size == state.numel()
    ):
        return state.clone()
    fill = torch.full(
        (size,), float("nan"), dtype=state.dtype, device=state.device
    )
    return fill.as_strided(
        state.shape, state.stride(), state.storage_offset()
    ).copy_(state)


def _storage_cpu(tensor):
    """Copy the full storage to check for unintended writes."""
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage()
    )
    return raw.cpu().clone()


def _commit(candidate, kwargs):
    """Run on a state copy and check storage boundaries."""
    before = {
        name: _storage_cpu(value)
        for name, value in kwargs.items()
        if torch.is_tensor(value) and name != "checkpoint_state"
    }
    state = _copy(kwargs["checkpoint_state"])
    orig_ptr = state.data_ptr()
    orig_storage = state.untyped_storage().data_ptr()
    actual = candidate(**dict(kwargs, checkpoint_state=state))
    for name, saved in before.items():
        assert torch.equal(
            _storage_cpu(kwargs[name]), saved
        ), f"{name} was modified"
    flat_n = state.untyped_storage().nbytes() // state.element_size()
    if (
        not state.is_contiguous()
        or state.storage_offset() != 0
        or flat_n != state.numel()
    ):
        flat = (
            torch.empty(0, dtype=state.dtype, device=state.device)
            .set_(state.untyped_storage())
            .cpu()
        )
        inside = torch.zeros(flat.numel(), dtype=torch.bool)
        idx_view = torch.arange(flat.numel()).as_strided(
            state.shape, state.stride(), state.storage_offset()
        )
        inside.scatter_(0, idx_view.reshape(-1), True)
        assert torch.isnan(flat[~inside]).all(), "storage outside view altered"
    if reference_mode_enabled():
        assert isinstance(actual, torch.Tensor)
        return actual
    assert actual is None, f"in-place op must return None, got {type(actual)}"
    assert state.data_ptr() == orig_ptr, "checkpoint_state data_ptr changed"
    assert (
        state.untyped_storage().data_ptr() == orig_storage
    ), "checkpoint_state storage changed"
    return state


@pytest.mark.parametrize(
    ("width", "dtype"),
    [(32, torch.float32), (64, torch.float16), (128, torch.bfloat16)],
)
def test_accepted_prefix_and_tracking_exact(width, dtype):
    dev = flaggems_sglang.device
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    layers, slots, heads, steps = 2, 4, 2, 2
    shape = (layers, slots, heads, steps, width)
    state = torch.full((layers, slots, heads, width, width), 0.25, device=dev)
    keys = torch.zeros((layers, slots, 1, steps, width), dtype=dtype)
    keys[..., 0] = 1
    values = torch.arange(layers * slots * heads * steps * width)
    values = (values.reshape(shape) % 97).to(dtype=dtype, device=dev)
    expected = state.clone()
    expected[:, 1, :, :, 0] = values[:, 1, :, 1, :].float()
    expected[:, 3, :, :, 0] = values[:, 1, :, 0, :].float()
    kwargs = dict(
        checkpoint_state=state,
        rawv_cache=values,
        rawk_cache=keys.to(dev),
        g_cache=torch.zeros(shape, dtype=torch.float32, device=dev),
        beta_cache=torch.ones(shape[:-1], dtype=torch.float32, device=dev),
        ssm_state_indices=torch.tensor([1, 2, -1], dtype=torch.int32).to(dev),
        accept_lens=torch.tensor([2, 0, 2], dtype=torch.int32).to(dev),
        mamba_track_indices=torch.tensor([3, -1, -1], dtype=torch.int32).to(
            dev
        ),
        mamba_steps_to_track=torch.tensor([0, -1, -1], dtype=torch.int32).to(
            dev
        ),
        use_qk_l2norm_in_kernel=False,
    )
    committed = _commit(candidate, kwargs)
    torch.testing.assert_close(committed, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "raw_dtype", [torch.bfloat16, torch.float16, torch.float32]
)
@pytest.mark.parametrize("use_l2norm", [True, False])
def test_homogeneous_dtypes_and_l2norm(raw_dtype, use_l2norm):
    dev = flaggems_sglang.device
    gen = torch.Generator(device=dev).manual_seed(229 + int(use_l2norm))
    kwargs = dict(
        checkpoint_state=torch.randn(
            (2, 5, 4, 128, 128), generator=gen, device=dev
        )
        * 0.25,
        rawv_cache=(
            torch.randn((2, 5, 4, 6, 128), generator=gen, device=dev) * 0.5
        ).to(raw_dtype),
        rawk_cache=(
            torch.randn((2, 5, 2, 6, 128), generator=gen, device=dev) * 0.5
        ).to(raw_dtype),
        g_cache=-torch.rand((2, 5, 4, 6, 128), generator=gen, device=dev)
        * 0.5,
        beta_cache=torch.rand((2, 5, 4, 6), generator=gen, device=dev) * 0.5,
        ssm_state_indices=torch.tensor([0, 2], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([5, 3], dtype=torch.int32, device=dev),
        mamba_track_indices=torch.tensor(
            [1, 3], dtype=torch.int32, device=dev
        ),
        mamba_steps_to_track=torch.tensor(
            [2, 0], dtype=torch.int32, device=dev
        ),
        use_qk_l2norm_in_kernel=use_l2norm,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**kwargs)
    candidate = get_candidate(OP_NAME, reference=reference)
    committed = _commit(candidate, kwargs)
    assert_close(committed, expected)


@pytest.mark.parametrize(
    ("layers", "hv", "kh", "v", "k", "win", "batch"),
    [
        (1, 4, 2, 64, 70, 6, 2),
        (1, 2, 1, 32, 192, 6, 2),
        (1, 8, 2, 128, 128, 16, 2),
        (4, 8, 4, 128, 128, 8, 4),
    ],
)
def test_gqa_unaligned_and_multiwindow_shapes(
    layers, hv, kh, v, k, win, batch
):
    dev = flaggems_sglang.device
    slots = batch * 2 + 1
    acc = (
        [13, 5]
        if win == 16
        else [min(win, (i * 3) % win + 2) for i in range(batch)]
    )
    trk = [batch + i for i in range(batch)]
    stp = [i % acc[i] for i in range(batch)]
    gen = torch.Generator(device=dev).manual_seed(200 + v + k + win)
    kwargs = dict(
        checkpoint_state=torch.randn(
            (layers, slots, hv, v, k), generator=gen, device=dev
        )
        * 0.25,
        rawv_cache=(
            torch.randn((layers, slots, hv, win, v), generator=gen, device=dev)
            * 0.5
        ).to(torch.bfloat16),
        rawk_cache=(
            torch.randn((layers, slots, kh, win, k), generator=gen, device=dev)
            * 0.5
        ).to(torch.bfloat16),
        g_cache=-torch.rand(
            (layers, slots, hv, win, k), generator=gen, device=dev
        )
        * 0.5,
        beta_cache=torch.rand(
            (layers, slots, hv, win), generator=gen, device=dev
        )
        * 0.5,
        ssm_state_indices=torch.arange(batch, dtype=torch.int32, device=dev),
        accept_lens=torch.tensor(acc, dtype=torch.int32, device=dev),
        mamba_track_indices=torch.tensor(trk, dtype=torch.int32, device=dev),
        mamba_steps_to_track=torch.tensor(stp, dtype=torch.int32, device=dev),
        use_qk_l2norm_in_kernel=True,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**kwargs)
    candidate = get_candidate(OP_NAME, reference=reference)
    committed = _commit(candidate, kwargs)
    assert_close(committed, expected)


_CASE_FACTORIES = [
    lambda cid=cid: dict(_inputs(cid), _case_id=cid) for cid in _SINGLE_CALL
]


@pytest.mark.parametrize(
    "case_idx", range(len(_CASE_FACTORIES)), ids=_SINGLE_CALL
)
def test_commit_kda_replayssm_spec_all_layers(case_idx):
    kwargs = _CASE_FACTORIES[case_idx]()
    check = kwargs.pop("check", None)
    if check is not None:
        reference = get_reference(OP_NAME)
        expected = reference(**kwargs)
        candidate = get_candidate(OP_NAME, reference=reference)
        actual = candidate(**kwargs)
        check(actual, expected)
        return
    case_id = kwargs.pop("_case_id")
    original = kwargs["checkpoint_state"].clone()
    reference = get_reference(OP_NAME)
    expected = reference(**kwargs)
    candidate = get_candidate(OP_NAME, reference=reference)
    committed = _commit(candidate, kwargs)
    if case_id == "R04":
        live = [slot for slot in _state_slots(case_id) if slot > -1]
        assert torch.isfinite(committed[:, live]).all()
    assert_close(committed, expected)
    if case_id in ("D05", "D06"):
        assert torch.equal(committed, original)


@pytest.mark.parametrize("case_id", sorted(_ROUNDS))
def test_commit_kda_replayssm_spec_all_layers_rounds(case_id):
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    expected_state = committed_state = None
    for round_index in range(len(_ROUNDS[case_id])):
        kwargs = _inputs(case_id, round_index, checkpoint=expected_state)
        expected = reference(**kwargs)
        if committed_state is not None:
            kwargs["checkpoint_state"] = committed_state
        committed_state = _commit(candidate, kwargs)
        assert_close(committed_state, expected)
        expected_state = expected


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
def test_rejected_suffix_and_snapshot_isolation(dt):
    dev = flaggems_sglang.device
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    gen = torch.Generator(device=dev).manual_seed(2026)
    s = torch.randn((1, 4, 8, 128, 128), generator=gen, device=dev) * 0.5
    rk = (torch.randn((1, 4, 2, 8, 128), generator=gen, device=dev) * 0.5).to(
        dt
    )
    rv = (torch.randn((1, 4, 8, 8, 128), generator=gen, device=dev) * 0.5).to(
        dt
    )
    gc = -5.0 * torch.sigmoid(
        torch.randn((1, 4, 8, 8, 128), generator=gen, device=dev)
    )
    bc = torch.sigmoid(torch.randn((1, 4, 8, 8), generator=gen, device=dev))
    idx = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    acc = torch.tensor([4, 2], dtype=torch.int32, device=dev)

    base_kw = dict(
        checkpoint_state=s,
        rawv_cache=rv,
        rawk_cache=rk,
        g_cache=gc,
        beta_cache=bc,
        ssm_state_indices=idx,
        accept_lens=acc,
    )
    out_untracked = _commit(candidate, base_kw)
    assert_close(out_untracked, reference(**base_kw))

    rk_nan, rv_nan = rk.clone(), rv.clone()
    gc_nan, bc_nan = gc.clone(), bc.clone()
    for t_buf in (rk_nan, rv_nan, gc_nan, bc_nan):
        t_buf[:, 1, :, 4:] = float("nan")
        t_buf[:, 2, :, 2:] = float("nan")
    trk_kw = dict(
        base_kw,
        rawv_cache=rv_nan,
        rawk_cache=rk_nan,
        g_cache=gc_nan,
        beta_cache=bc_nan,
        mamba_track_indices=torch.tensor(
            [3, -1], dtype=torch.int32, device=dev
        ),
        mamba_steps_to_track=torch.tensor(
            [1, -1], dtype=torch.int32, device=dev
        ),
    )
    out_tracked = _commit(candidate, trk_kw)
    assert out_tracked.isfinite().all()
    assert torch.equal(out_tracked[:, 1], out_untracked[:, 1])
    assert torch.equal(out_tracked[:, 2], out_untracked[:, 2])
    assert_close(out_tracked, reference(**trk_kw))

    gc_later = gc.clone()
    gc_later[:, 1, :, 2:, :] = -4.5
    later_kw = dict(
        trk_kw,
        rawv_cache=rv,
        rawk_cache=rk,
        g_cache=gc_later,
        beta_cache=bc,
    )
    out_later = _commit(candidate, later_kw)
    assert torch.equal(out_later[:, 3], out_tracked[:, 3])


def test_outer_strided_wide_k_preserves_guard_slots():
    dev = flaggems_sglang.device
    gen = torch.Generator(device=dev).manual_seed(97)
    backing = torch.full((1, 6, 2, 9, 257), -7.0, device=dev)
    view = backing[:, 1::2]
    view.copy_(torch.randn((1, 3, 2, 9, 257), generator=gen, device=dev) * 0.2)
    kwargs = dict(
        checkpoint_state=view,
        rawv_cache=(
            torch.randn((1, 3, 2, 3, 9), generator=gen, device=dev) * 0.5
        ).to(torch.bfloat16),
        rawk_cache=(
            torch.randn((1, 3, 1, 3, 257), generator=gen, device=dev) * 0.5
        ).to(torch.bfloat16),
        g_cache=-torch.rand((1, 3, 2, 3, 257), generator=gen, device=dev)
        * 0.5,
        beta_cache=torch.rand((1, 3, 2, 3), generator=gen, device=dev) * 0.5,
        ssm_state_indices=torch.tensor([0], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([3], dtype=torch.int32, device=dev),
        mamba_track_indices=torch.tensor([2], dtype=torch.int32, device=dev),
        mamba_steps_to_track=torch.tensor([1], dtype=torch.int32, device=dev),
        use_qk_l2norm_in_kernel=True,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**dict(kwargs, checkpoint_state=view.clone()))
    candidate = get_candidate(OP_NAME, reference=reference)
    ret = candidate(**kwargs)
    committed = ret if reference_mode_enabled() else view
    if not reference_mode_enabled():
        assert ret is None
    assert_close(committed, expected)
    assert (backing[:, ::2] == -7.0).all()


@pytest.mark.parametrize(
    ("k_dim", "v_dim", "raw_dtype", "use_norm", "zero_cache"),
    [
        (64, 16, torch.float32, False, "checkpoint_state"),
        (64, 16, torch.float32, True, "rawk_cache"),
        (128, 128, torch.bfloat16, True, "rawv_cache"),
    ],
)
def test_single_slot_multilayer_zero_stride(
    k_dim, v_dim, raw_dtype, use_norm, zero_cache
):
    dev = flaggems_sglang.device
    gen = torch.Generator(device=dev).manual_seed(3017 + k_dim)
    state = torch.randn((2, 1, 1, v_dim, k_dim), generator=gen, device=dev)
    state.mul_(0.1)
    rawv = torch.randn(
        (2, 1, 1, 2, v_dim), generator=gen, device=dev, dtype=raw_dtype
    )
    rawk = torch.randn(
        (2, 1, 1, 2, k_dim), generator=gen, device=dev, dtype=raw_dtype
    )
    gate = -torch.rand((2, 1, 1, 2, k_dim), generator=gen, device=dev) * 0.2
    beta = torch.rand((2, 1, 1, 2), generator=gen, device=dev) * 0.5
    kwargs = dict(
        checkpoint_state=state,
        rawv_cache=rawv,
        rawk_cache=rawk,
        g_cache=gate,
        beta_cache=beta,
        ssm_state_indices=torch.tensor([0], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([2], dtype=torch.int32, device=dev),
        use_qk_l2norm_in_kernel=use_norm,
    )
    tgt = kwargs[zero_cache]
    kwargs[zero_cache] = tgt.as_strided(
        tgt.shape, (tgt.stride(0), 0, *tgt.stride()[2:])
    )
    assert kwargs[zero_cache].is_contiguous()
    reference = get_reference(OP_NAME)
    expected = reference(**kwargs)
    candidate = get_candidate(OP_NAME, reference=reference)
    committed = _commit(candidate, kwargs)
    assert_close(committed, expected)


@pytest.mark.parametrize(
    ("k_dim", "raw_dtype"),
    [
        (256, torch.float32),
        (257, torch.bfloat16),
        (384, torch.float16),
    ],
)
def test_wide_k_zero_key_no_nan(k_dim, raw_dtype):
    dev = flaggems_sglang.device
    rv_val = 65504.0 if raw_dtype == torch.float16 else 1e36
    kwargs = dict(
        checkpoint_state=torch.zeros(
            (1, 1, 1, 1, k_dim), dtype=torch.float32, device=dev
        ),
        rawv_cache=torch.full(
            (1, 1, 1, 1, 1), rv_val, dtype=raw_dtype, device=dev
        ),
        rawk_cache=torch.zeros(
            (1, 1, 1, 1, k_dim), dtype=raw_dtype, device=dev
        ),
        g_cache=torch.zeros(
            (1, 1, 1, 1, k_dim), dtype=torch.float32, device=dev
        ),
        beta_cache=torch.full(
            (1, 1, 1, 1), 0.5, dtype=torch.float32, device=dev
        ),
        ssm_state_indices=torch.zeros(1, dtype=torch.int32, device=dev),
        accept_lens=torch.ones(1, dtype=torch.int32, device=dev),
        use_qk_l2norm_in_kernel=True,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**kwargs)
    candidate = get_candidate(OP_NAME, reference=reference)
    committed = _commit(candidate, kwargs)
    assert not torch.isnan(committed).any()
    assert_close(committed, expected)


@pytest.mark.parametrize("use_norm", [True, False])
def test_beta_layer_stride_consistency(use_norm):
    dev = flaggems_sglang.device
    g = torch.Generator(device=dev).manual_seed(20261225)
    layers, slots, hv, v, k, win = 2, 3, 2, 128, 128, 5
    state = (
        torch.randn((layers, slots, hv, v, k), device=dev, generator=g) * 0.25
    )
    rawv = (
        torch.randn(
            (layers, slots, hv, win, v),
            dtype=torch.bfloat16,
            device=dev,
            generator=g,
        )
        * 0.5
    )
    rawk = (
        torch.randn(
            (layers, slots, hv, win, k),
            dtype=torch.bfloat16,
            device=dev,
            generator=g,
        )
        * 0.5
    )
    gate = -torch.rand((layers, slots, hv, win, k), device=dev, generator=g)
    gate.mul_(0.2)
    beta_base = (
        torch.rand((layers, slots, hv, win), device=dev, generator=g) * 0.5
    )
    beta_pad = torch.empty(
        (layers, slots + 1, hv, win), dtype=torch.float32, device=dev
    )
    beta_pad[:, :slots].copy_(beta_base)
    beta_pad[:, slots:].fill_(99.0)
    base_kw = dict(
        rawv_cache=rawv,
        rawk_cache=rawk,
        g_cache=gate,
        ssm_state_indices=torch.tensor([0, 2], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([5, 3], dtype=torch.int32, device=dev),
        mamba_track_indices=torch.tensor(
            [1, -1], dtype=torch.int32, device=dev
        ),
        mamba_steps_to_track=torch.tensor(
            [2, 0], dtype=torch.int32, device=dev
        ),
        use_qk_l2norm_in_kernel=use_norm,
    )
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    kw_contig = dict(
        checkpoint_state=state.clone(), beta_cache=beta_base, **base_kw
    )
    kw_padded = dict(
        checkpoint_state=state.clone(),
        beta_cache=beta_pad[:, :slots],
        **base_kw,
    )
    expected = reference(**kw_contig)
    out_contig = _commit(candidate, kw_contig)
    out_padded = _commit(candidate, kw_padded)
    assert_close(out_contig, expected)
    assert_close(out_padded, expected)
    assert_close(out_padded, out_contig)


@pytest.mark.parametrize(
    ("rv_dtype", "rk_dtype", "use_norm"),
    [
        (torch.bfloat16, torch.float16, True),
        (torch.float16, torch.bfloat16, True),
        (torch.float32, torch.bfloat16, True),
        (torch.bfloat16, torch.float32, False),
        (torch.float32, torch.float16, True),
        (torch.float16, torch.float32, False),
    ],
)
def test_mixed_dtype_replay(rv_dtype, rk_dtype, use_norm):
    dev = flaggems_sglang.device
    g = torch.Generator(device=dev).manual_seed(20261226)
    layers, slots, hv, kh, v, k, win = 2, 4, 4, 2, 128, 128, 5
    kwargs = dict(
        checkpoint_state=torch.randn(
            (layers, slots, hv, v, k), device=dev, generator=g
        )
        * 0.25,
        rawv_cache=torch.randn(
            (layers, slots, hv, win, v),
            dtype=rv_dtype,
            device=dev,
            generator=g,
        )
        * 0.5,
        rawk_cache=torch.randn(
            (layers, slots, kh, win, k),
            dtype=rk_dtype,
            device=dev,
            generator=g,
        )
        * 0.5,
        g_cache=-torch.rand(
            (layers, slots, hv, win, k), device=dev, generator=g
        )
        * 0.2,
        beta_cache=torch.rand(
            (layers, slots, hv, win), device=dev, generator=g
        )
        * 0.5,
        ssm_state_indices=torch.tensor([0, 2], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([5, 3], dtype=torch.int32, device=dev),
        mamba_track_indices=torch.tensor(
            [1, 3], dtype=torch.int32, device=dev
        ),
        mamba_steps_to_track=torch.tensor(
            [2, 1], dtype=torch.int32, device=dev
        ),
        use_qk_l2norm_in_kernel=use_norm,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**kwargs)
    candidate = get_candidate(OP_NAME, reference=reference)
    committed = _commit(candidate, kwargs)
    assert_close(committed, expected)


@pytest.mark.parametrize(
    ("k_dim", "v_dim", "raw_dtype", "offsets"),
    [
        (128, 32, torch.bfloat16, (1, 0, 1, 0, 0)),
        (64, 16, torch.bfloat16, (1, 1, 1, 1, 1)),
        (128, 16, torch.float16, (2, 3, 1, 2, 3)),
        (257, 16, torch.float32, (1, 2, 3, 1, 2)),
    ],
)
def test_multi_cache_offset_sentinels(k_dim, v_dim, raw_dtype, offsets):
    dev = flaggems_sglang.device
    g = torch.Generator(device=dev).manual_seed(20261228 + k_dim)
    layers, slots, hv, win, tail_pad = 2, 3, 2, 4, 5

    def make_buf(shape, dt, off, sentinel, scale=0.25, neg=False):
        n_el = 1
        for d in shape:
            n_el *= d
        backing = torch.full(
            (off + n_el + tail_pad,), sentinel, dtype=dt, device=dev
        )
        vals = (
            -torch.rand(n_el, dtype=dt, device=dev, generator=g) * scale
            if neg
            else torch.randn(n_el, dtype=dt, device=dev, generator=g) * scale
        )
        backing[off : off + n_el].copy_(vals)
        return backing, backing[off : off + n_el].view(shape), off, off + n_el

    s_b, state, s0, s1 = make_buf(
        (layers, slots, hv, v_dim, k_dim), torch.float32, offsets[0], -77.5
    )
    rv_b, rv, _, _ = make_buf(
        (layers, slots, hv, win, v_dim), raw_dtype, offsets[1], 13.0, 0.5
    )
    rk_b, rk, _, _ = make_buf(
        (layers, slots, hv, win, k_dim), raw_dtype, offsets[2], -11.0, 0.5
    )
    g_b, gate, _, _ = make_buf(
        (layers, slots, hv, win, k_dim),
        torch.float32,
        offsets[3],
        -33.0,
        0.2,
        neg=True,
    )
    b_b, beta, _, _ = make_buf(
        (layers, slots, hv, win), torch.float32, offsets[4], 55.0, 0.5
    )
    beta.abs_().clamp_(max=0.5)
    s_pre, s_post = s_b[:s0].clone(), s_b[s1:].clone()
    ro_saved = [x.clone() for x in (rv_b, rk_b, g_b, b_b)]
    kwargs = dict(
        checkpoint_state=state,
        rawv_cache=rv,
        rawk_cache=rk,
        g_cache=gate,
        beta_cache=beta,
        ssm_state_indices=torch.tensor([0, 2], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([4, 2], dtype=torch.int32, device=dev),
        mamba_track_indices=torch.tensor(
            [1, -1], dtype=torch.int32, device=dev
        ),
        mamba_steps_to_track=torch.tensor(
            [2, 0], dtype=torch.int32, device=dev
        ),
        use_qk_l2norm_in_kernel=True,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**dict(kwargs, checkpoint_state=state.clone()))
    candidate = get_candidate(OP_NAME, reference=reference)
    ret = candidate(**kwargs)
    committed = ret if reference_mode_enabled() else state
    if not reference_mode_enabled():
        assert ret is None
    assert torch.equal(s_b[:s0], s_pre)
    assert torch.equal(s_b[s1:], s_post)
    for buf, saved in zip((rv_b, rk_b, g_b, b_b), ro_saved):
        assert torch.equal(buf, saved)
    assert_close(committed, expected)


@pytest.mark.parametrize(
    ("meta_mode", "offset_slice", "k_dim"),
    [
        ("all_int64", False, 64),
        ("dflash_mixed", False, 128),
        ("dflash_mixed", True, 128),
        ("eagle_mixed_wide", False, 256),
    ],
)
def test_mixed_meta_i32_i64_and_outer_strided_views(
    meta_mode, offset_slice, k_dim
):
    dev = flaggems_sglang.device
    v_dim = 32 if k_dim == 256 else k_dim
    g = torch.Generator(device=dev).manual_seed(
        610 + k_dim + int(offset_slice)
    )
    layers, slots, hv, kh, win = 2, 6, 4, 2, 6
    start, ls, ss = int(offset_slice), (2 if offset_slice else 1), 2

    def place_strided(shape, dt, scale, neg=False, sentinel=-7.0):
        padded = (shape[0] * ls + start, shape[1] * ss + start, *shape[2:])
        buf = torch.full(padded, sentinel, dtype=dt, device=dev)
        view = buf[start::ls, start::ss]
        vals = (
            -torch.rand(shape, dtype=dt, device=dev, generator=g) * scale
            if neg
            else torch.randn(shape, dtype=dt, device=dev, generator=g) * scale
        )
        view.copy_(vals)
        return buf, view

    def make_meta(vals, dt, stride=2):
        buf = torch.full((len(vals) * stride,), -9, dtype=dt, device=dev)
        buf[::stride].copy_(torch.tensor(vals, dtype=dt, device=dev))
        return buf[::stride]

    rv_dt = (
        torch.float16
        if (meta_mode == "dflash_mixed" and offset_slice)
        else torch.bfloat16
    )
    st_buf, st_view = place_strided(
        (layers, slots, hv, v_dim, k_dim), torch.float32, 0.25
    )
    _, rv_view = place_strided(
        (layers, slots, hv, win, v_dim), rv_dt, 0.5, sentinel=0.0
    )
    _, rk_view = place_strided(
        (layers, slots, kh, win, k_dim), torch.bfloat16, 0.5, sentinel=0.0
    )
    _, g_view = place_strided(
        (layers, slots, hv, win, k_dim), torch.float32, 0.3, True, 0.0
    )
    _, b_view = place_strided(
        (layers, slots, hv, win), torch.float32, 0.5, sentinel=0.0
    )
    b_view.abs_().clamp_(max=0.5)

    idx_dt = torch.int64 if meta_mode == "all_int64" else torch.int32
    acc_dt = torch.int64
    trk_dt = (
        torch.int64
        if meta_mode in ("all_int64", "eagle_mixed_wide")
        else torch.int32
    )
    stp_dt = torch.int32 if meta_mode == "eagle_mixed_wide" else torch.int64

    kwargs = dict(
        checkpoint_state=st_view,
        rawv_cache=rv_view,
        rawk_cache=rk_view,
        g_cache=g_view,
        beta_cache=b_view,
        ssm_state_indices=make_meta([0, 2], idx_dt),
        accept_lens=make_meta([5, 3], acc_dt),
        mamba_track_indices=make_meta([1, 3], trk_dt),
        mamba_steps_to_track=make_meta([2, 0], stp_dt),
        use_qk_l2norm_in_kernel=True,
    )
    reference = get_reference(OP_NAME)
    expected = reference(**dict(kwargs, checkpoint_state=st_view.clone()))
    candidate = get_candidate(OP_NAME, reference=reference)
    ret = candidate(**kwargs)
    committed = ret if reference_mode_enabled() else st_view
    if not reference_mode_enabled():
        assert ret is None
    assert_close(committed, expected)
    if offset_slice:
        assert (st_buf[0] == -7.0).all()
        assert (st_buf[:, 0] == -7.0).all()


@pytest.mark.parametrize("gap", [0, 1])
def test_interleaved_and_coprime_disjoint_views(gap):
    dev = flaggems_sglang.device
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    raw = torch.zeros(3 * 8448, device=dev)
    sv = raw.as_strided((1, 3, 1, 64, 128), (3 * 8448, 8448, 8192, 128, 1))
    kv = raw.as_strided(
        (1, 3, 1, 1, 128), (3 * 8448, 8448 + gap, 128, 128, 1), 8192
    )
    sv.fill_(0.25)
    kv.fill_(0.125)
    kw = dict(
        rawv_cache=torch.ones(1, 3, 1, 1, 64, device=dev),
        rawk_cache=kv,
        g_cache=torch.zeros(1, 3, 1, 1, 128, device=dev),
        beta_cache=torch.ones(1, 3, 1, 1, device=dev),
        ssm_state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
        accept_lens=torch.tensor([1], dtype=torch.int32, device=dev),
    )
    expected = reference(checkpoint_state=sv.clone(), **kw)
    ret = candidate(checkpoint_state=sv, **kw)
    committed = ret if reference_mode_enabled() else sv
    if not reference_mode_enabled():
        assert ret is None
    assert_close(committed, expected)

    if gap == 1:
        tile = 64 * 128
        st_il = torch.zeros(8 * tile, device=dev).as_strided(
            (2, 3, 1, 64, 128), (3 * tile, 2 * tile, tile, 128, 1)
        )
        il_kw = dict(
            rawv_cache=torch.full((2, 3, 1, 1, 64), 0.125, device=dev),
            rawk_cache=torch.full((2, 3, 1, 1, 128), 0.125, device=dev),
            g_cache=torch.zeros(2, 3, 1, 1, 128, device=dev),
            beta_cache=torch.ones(2, 3, 1, 1, device=dev),
            ssm_state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
            accept_lens=torch.tensor([1], dtype=torch.int32, device=dev),
        )
        exp_il = reference(checkpoint_state=st_il.clone(), **il_kw)
        ret_il = candidate(checkpoint_state=st_il, **il_kw)
        got_il = ret_il if reference_mode_enabled() else st_il
        if not reference_mode_enabled():
            assert ret_il is None
        assert_close(got_il, exp_il)


def test_input_contracts():
    reference = get_reference(OP_NAME)
    candidate = get_candidate(OP_NAME, reference=reference)
    if reference_mode_enabled():
        pytest.skip("input validation contract is verified on candidate")
    dev = flaggems_sglang.device
    base = dict(
        checkpoint_state=torch.zeros(
            (1, 2, 4, 32, 32), dtype=torch.float32, device=dev
        ),
        rawv_cache=torch.zeros(
            (1, 2, 4, 4, 32), dtype=torch.bfloat16, device=dev
        ),
        rawk_cache=torch.zeros(
            (1, 2, 2, 4, 32), dtype=torch.bfloat16, device=dev
        ),
        g_cache=torch.zeros((1, 2, 4, 4, 32), dtype=torch.float32, device=dev),
        beta_cache=torch.zeros((1, 2, 4, 4), dtype=torch.float32, device=dev),
        ssm_state_indices=torch.zeros((1,), dtype=torch.int32, device=dev),
        accept_lens=torch.zeros((1,), dtype=torch.int32, device=dev),
    )

    empty = dict(
        base,
        ssm_state_indices=torch.empty((0,), dtype=torch.int32, device=dev),
        accept_lens=torch.empty((0,), dtype=torch.int32, device=dev),
    )
    assert candidate(**empty) is None

    s = base["checkpoint_state"]
    gate = base["g_cache"]
    beta = base["beta_cache"]
    idx = base["ssm_state_indices"]
    bad_overrides = [
        {"checkpoint_state": s[0]},
        {"beta_cache": beta.unsqueeze(-1)},
        {"checkpoint_state": s.bfloat16()},
        {"g_cache": gate.bfloat16()},
        {"beta_cache": beta.half()},
        {"accept_lens": idx.repeat(2)},
        {"mamba_track_indices": idx},
        {"mamba_steps_to_track": idx},
        {"mamba_track_indices": idx.repeat(2), "mamba_steps_to_track": idx},
        {"rawk_cache": base["rawv_cache"][:, :, :3]},
        {"rawv_cache": base["rawv_cache"][..., :16]},
    ]
    for override in bad_overrides:
        with pytest.raises(ValueError):
            candidate(**{**base, **override})

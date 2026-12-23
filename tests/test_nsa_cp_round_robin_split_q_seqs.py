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

"""Check local query lengths and request indices for each rank."""

import pytest
import torch

from flaggems_sglang.reference import get_reference
from flaggems_sglang.reference_candidate import get_candidate
from flaggems_sglang.runtime import torch_device_fn

from . import conftest as cfg

pytestmark = pytest.mark.nsa_cp_round_robin_split_q_seqs


def _rank_cases(label, cp_size, ranks, pattern, repetitions=1):
    return [
        (f"{label}_r{rank}", cp_size, rank, pattern, repetitions)
        for rank in ranks
    ]


_BENCH_CASES = (
    _rank_cases("deepseek_1k", 8, (0,), (1024,))
    + _rank_cases("deepseek_8k", 8, (7,), (8192,))
    + _rank_cases("deepseek_16k", 8, (0,), (16384,))
    + _rank_cases("sglang_mixed", 4, range(4), (1534, 161, 353))
    + _rank_cases("glm_mixed", 4, range(4), (384, 512, 512, 640))
    + _rank_cases("glm_uniform", 4, (0, 3), (1024,), repetitions=4)
    + _rank_cases("chunk_b8", 8, (0, 7), (1023, 1025, 2047, 4097), 2)
    + _rank_cases("chunk_b24", 8, (0, 7), (1534, 161, 353), 8)
    + _rank_cases("chunk_b64", 8, (0, 7), (127, 129, 255, 513), 16)
    + _rank_cases("chunk_tail", 8, (7,), (16383,))
    + _rank_cases("chunk_b128", 8, (0, 7), (63, 65, 127, 257), 32)
    + _rank_cases("short_b64", 8, (0, 7), tuple(range(1, 9)), 8)
    + _rank_cases("smoke_unsplit", 1, (0,), (3, 2, 5))
    + _rank_cases("smoke_uneven", 2, (0, 1), (3, 1, 4, 2))
    + _rank_cases("smoke_filter_empty", 4, (3,), (1, 0, 7, 3, 2))
    + _rank_cases("smoke_empty_output", 4, (3,), (1,))
)

_EDGE_CASES = [
    ("empty_input", 4, 3, (), 1, torch.int32, False),
    ("single_int32_max", 4, 0, ((1 << 31) - 1,), 1, torch.int32, False),
    (
        "prefix_exceeds_int32",
        8,
        2,
        (300_000_003, 1_000_000_001),
        16,
        torch.int32,
        False,
    ),
    ("dense_non_pow2_cp5", 5, 2, (19, 32, 45, 55), 17, torch.int32, False),
    ("dense_partial_tile", 8, 5, (37, 41, 59), 11, torch.int32, False),
    (
        "sparse_partial_tile",
        8,
        3,
        (0, 1, 8, 2, 4, 1, 0),
        5,
        torch.int32,
        False,
    ),
    (
        "sparse_uneven_long",
        8,
        3,
        (0, 1, 81, 2, 95, 17),
        6,
        torch.int32,
        False,
    ),
    ("non_pow2_cp3_n130", 3, 0, (0, 1, 2, 3, 19), 26, torch.int32, False),
    ("non_pow2_cp5_n255", 5, 4, (0, 1, 2, 3, 19), 51, torch.int32, False),
    ("pow2_cp8_n255", 8, 7, (0, 1, 2, 3, 19), 51, torch.int32, False),
    ("int64_dense_b64", 8, 7, (127, 129, 255, 513), 16, torch.int64, False),
    (
        "int64_sparse_b64",
        8,
        3,
        (0, 1, 2, 3, 4, 5, 6, 7),
        8,
        torch.int64,
        False,
    ),
    ("unaligned_slice_b24", 8, 0, (1534, 161, 353), 8, torch.int32, True),
    ("unaligned_slice_b4", 4, 2, (384, 512, 512, 640), 1, torch.int32, True),
]

_BOUNDARY_LENGTHS = (
    2,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    191,
    192,
    193,
    255,
    256,
    257,
    511,
    512,
    513,
    1025,
)
_TILE_BOUNDARY_CASES = [
    (
        f"tile_dense_n{n}",
        8,
        n % 8,
        tuple(9 + ((i * 5) % 23) for i in range(n)),
        1,
        torch.int32,
        False,
    )
    for n in _BOUNDARY_LENGTHS
] + [
    (
        f"tile_sparse_n{n}",
        8,
        (n * 3) % 8,
        tuple((i * 3) % 7 for i in range(n)),
        1,
        torch.int32,
        False,
    )
    for n in (
        7,
        8,
        9,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        1024,
    )
]

# Include ranks beyond the exact integer range of float32.
_CP_DOMAIN_CASES = [
    (
        f"nonpow2_cp{cp}_r{rk}_n{n}",
        cp,
        rk,
        (0, 1, cp - 1, cp, cp + 7),
        rep,
        torch.int32,
        False,
    )
    for cp, rk, n, rep in (
        (3, 1, 35, 7),
        (3, 2, 65, 13),
        (5, 0, 65, 13),
        (6, 5, 70, 14),
        (7, 3, 75, 15),
        (7, 6, 260, 52),
        (9, 4, 130, 26),
        (12, 11, 65, 13),
        (15, 7, 135, 27),
        (17, 16, 85, 17),
        (31, 15, 155, 31),
        (63, 62, 130, 26),
        (127, 64, 260, 52),
        (255, 254, 515, 103),
        (1000, 999, 130, 26),
        (65535, 32767, 65, 13),
        (65537, 65536, 65, 13),
    )
] + [
    (f"large_pow2_cp{cp}_r{rk}_n{n}", cp, rk, pat, rep, torch.int32, False)
    for cp, rk, n, pat, rep in (
        (65536, 0, 17, (0, 1, 65535, 65536, 131073), 4),
        (65536, 65535, 65, (65535, 1, 0, 65536, 2), 13),
        (65536, 12345, 257, (32768, 32769, 100000), 86),
        (131072, 0, 9, (131071, 1, 262144), 3),
        (131072, 131071, 64, (65536, 65536, 131073, 0), 16),
        (131072, 77777, 129, (100000, 31072, 500000), 43),
        (1 << 20, (1 << 20) - 1, 65, ((1 << 20) - 1, 2, 1 << 21, 0, 5), 13),
        (1 << 24, 0, 64, (1 << 23, 1 << 23, (1 << 24) + 7, 0), 16),
        (1 << 24, (1 << 24) - 1, 128, (1, (1 << 24) - 1, 1 << 25, 3), 32),
        (1 << 29, (1 << 29) - 1, 32, ((1 << 29) - 1, 1, 1 << 30, 0), 8),
        (1 << 30, 0, 64, (1 << 29, 1 << 29, (1 << 30) + 1, 0), 16),
    )
]

_DTYPE_CASES = [
    ("int8_empty", 4, 0, (), 1, torch.int8, False),
    ("int8_odd_n3", 4, 1, (4, 5, 7), 1, torch.int8, False),
    ("int8_n65_dense", 4, 3, (8, 12, 15, 4, 9), 13, torch.int8, False),
    ("int8_n200_idx_gt127", 8, 0, (16, 24, 8, 32), 50, torch.int8, False),
    ("int8_n260_sparse_gt127", 8, 5, (0, 1, 2, 9, 0), 52, torch.int8, False),
    ("int8_unaligned_n200", 4, 2, (5, 7, 0, 11), 50, torch.int8, True),
    ("uint8_empty", 8, 7, (), 1, torch.uint8, False),
    ("uint8_odd_n3", 4, 0, (255, 1, 0), 1, torch.uint8, False),
    ("uint8_max255_n65", 8, 7, (255, 255, 0, 1, 128), 13, torch.uint8, False),
    ("uint8_n200_nonpow2", 5, 3, (200, 55, 0, 12, 7), 40, torch.uint8, False),
    (
        "uint8_unaligned_n65",
        8,
        1,
        (64, 128, 192, 255, 1),
        13,
        torch.uint8,
        True,
    ),
    ("int16_empty", 4, 2, (), 1, torch.int16, False),
    ("int16_odd_n3_view", 4, 0, (16, 32, 48), 1, torch.int16, False),
    ("int16_odd_n65", 8, 6, (1000, 2047, 0, 7, 32767), 13, torch.int16, False),
    ("int16_n257_nonpow2", 7, 4, (30000, 17, 0, 5), 65, torch.int16, False),
    ("int16_unaligned_n17", 4, 3, (32767, 1, 0), 6, torch.int16, True),
    ("int64_empty", 8, 0, (), 1, torch.int64, False),
    (
        "int64_odd_n3_large",
        8,
        5,
        (1 << 40, 7, (1 << 42) + 3),
        1,
        torch.int64,
        False,
    ),
    (
        "int64_n129_large",
        8,
        7,
        ((1 << 35) + 1, 0, (1 << 36) + 7),
        43,
        torch.int64,
        False,
    ),
    (
        "int64_nonpow2_cp7_n65",
        7,
        6,
        ((1 << 38) + 5, 2, 0, 19, 7),
        13,
        torch.int64,
        False,
    ),
    (
        "int64_unaligned_n65",
        4,
        1,
        ((1 << 34) + 3, 1, 0, 8, 5),
        13,
        torch.int64,
        True,
    ),
    ("all_zero_n1", 4, 0, (0,), 1, torch.int32, False),
    ("all_zero_n64", 8, 7, (0,), 64, torch.int32, False),
    ("all_zero_n257", 8, 3, (0,), 257, torch.int32, False),
    ("sub_cp_empty_n128", 128, 127, (1,), 127, torch.int32, False),
]

ALL_CASES = (
    [
        (name, cp_size, rank, pattern, reps, torch.int32, False)
        for name, cp_size, rank, pattern, reps in _BENCH_CASES
    ]
    + _EDGE_CASES
    + _TILE_BOUNDARY_CASES
    + _CP_DOMAIN_CASES
    + _DTYPE_CASES
)


def _load_ops():
    reference = get_reference("nsa_cp_round_robin_split_q_seqs")
    try:
        candidate = get_candidate(
            "nsa_cp_round_robin_split_q_seqs", reference=reference
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("attention/nsa_cp_round_robin_split_q_seqs not found")
    return reference, candidate


def _check_outputs(actual, expected, device, expected_dtype):
    act_q_cpu, act_q_dev, act_ids_cpu, act_ids_dev = actual
    exp_q_cpu, exp_q_dev, exp_ids_cpu, exp_ids_dev = expected

    assert act_q_cpu == exp_q_cpu
    assert act_ids_cpu == exp_ids_cpu
    assert act_q_dev.device.type == torch.device(device).type
    assert act_ids_dev.device.type == torch.device(device).type
    assert act_q_dev.dtype == expected_dtype
    assert act_ids_dev.dtype == torch.int32
    torch.testing.assert_close(
        act_q_dev.cpu(), exp_q_dev.cpu(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        act_ids_dev.cpu(), exp_ids_dev.cpu(), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "case", ALL_CASES, ids=[case[0] for case in ALL_CASES]
)
def test_nsa_cp_round_robin_split_q_seqs(case):
    _, cp_size, rank, pattern, reps, dtype, unaligned = case
    lengths_cpu = list(pattern) * reps

    if unaligned:
        padded = [123] + lengths_cpu
        lengths_dev = torch.tensor(padded, dtype=dtype, device=cfg.device)[1:]
    else:
        lengths_dev = torch.tensor(lengths_cpu, dtype=dtype, device=cfg.device)

    reference, candidate = _load_ops()
    ref_tensor = lengths_dev.cpu() if cfg.TO_CPU else lengths_dev
    expected = reference(lengths_cpu, ref_tensor, cp_size=cp_size, rank=rank)
    try:
        actual = candidate(
            lengths_cpu, lengths_dev, cp_size=cp_size, rank=rank
        )
    except NotImplementedError:
        pytest.skip("nsa_cp_round_robin_split_q_seqs not yet implemented")
        return

    _check_outputs(actual, expected, cfg.device, dtype)


_LAYOUT_SPECS = [
    ("offset1_tight_n9", 8, 3, torch.int32, "offset", 1, 9),
    ("offset2_tight_n17", 4, 1, torch.int32, "offset", 2, 17),
    ("offset3_tight_n33", 8, 7, torch.int32, "offset", 3, 33),
    ("offset5_tight_n65", 8, 0, torch.int32, "offset", 5, 65),
    ("offset7_tight_n257", 8, 5, torch.int32, "offset", 7, 257),
    ("offset9_nonpow2_n65", 5, 2, torch.int32, "offset", 9, 65),
    ("stride2_n1", 4, 0, torch.int32, "stride", 2, 1),
    ("stride2_n15", 8, 3, torch.int32, "stride", 2, 15),
    ("stride2_n64", 8, 7, torch.int32, "stride", 2, 64),
    ("stride3_n65", 4, 2, torch.int32, "stride", 3, 65),
    ("stride5_n129", 8, 1, torch.int32, "stride", 5, 129),
    ("stride7_nonpow2_n65", 7, 4, torch.int32, "stride", 7, 65),
    ("stride2_int16_n65", 8, 5, torch.int16, "stride", 2, 65),
    ("stride3_int64_n65", 8, 6, torch.int64, "stride", 3, 65),
    ("large_stride1024_n9", 8, 0, torch.int32, "stride", 1024, 9),
    ("large_stride65537_n5", 4, 3, torch.int32, "stride", 65537, 5),
    ("broadcast_stride0_n65", 8, 3, torch.int32, "bcast", 0, 65),
    ("broadcast_nonpow2_n129", 5, 4, torch.int32, "bcast", 0, 129),
    ("multi_int32_max_pow2_n65", 8, 7, torch.int32, "imax", 0, 65),
    ("multi_int32_max_cp5_n65", 5, 4, torch.int32, "imax", 0, 65),
]


@pytest.mark.parametrize(
    "spec", _LAYOUT_SPECS, ids=[s[0] for s in _LAYOUT_SPECS]
)
def test_nsa_extreme_layouts_and_i32_limits(spec):
    _, cp_size, rank, dtype, kind, param, n = spec
    reference, candidate = _load_ops()
    vals = [((i * 37 + 5) % 113) for i in range(n)]
    if kind == "offset":
        raw = torch.tensor([77] * param + vals, dtype=dtype, device=cfg.device)
        dev_t = raw[param:]
    elif kind == "stride":
        buf = torch.zeros(n * param, dtype=dtype, device=cfg.device)
        buf[::param] = torch.tensor(vals, dtype=dtype, device=cfg.device)
        dev_t = buf[::param]
    elif kind == "bcast":
        vals = [37] * n
        dev_t = torch.tensor([37], dtype=dtype, device=cfg.device).expand(n)
    else:
        imax = (1 << 31) - 1
        vals = [imax if (i % 2 == 0) else (imax - 1) for i in range(n)]
        dev_t = torch.tensor(vals, dtype=dtype, device=cfg.device)

    expected = reference(vals, dev_t.cpu(), cp_size=cp_size, rank=rank)
    actual = candidate(vals, dev_t, cp_size=cp_size, rank=rank)
    _check_outputs(actual, expected, cfg.device, dtype)


@pytest.mark.parametrize("cp_size", [1, 2, 3, 4, 5, 7, 8, 16])
def test_nsa_all_ranks_token_conservation(cp_size):
    reference, candidate = _load_ops()
    base = [0, 1, cp_size - 1, cp_size, cp_size + 1, 3 * cp_size + 2, 0, 19]
    vals = base * 17
    dev_t = torch.tensor(vals, dtype=torch.int32, device=cfg.device)
    total_tokens = 0
    for rk in range(cp_size):
        exp = reference(vals, dev_t.cpu(), cp_size=cp_size, rank=rk)
        act = candidate(vals, dev_t, cp_size=cp_size, rank=rk)
        _check_outputs(act, exp, cfg.device, torch.int32)
        ids = act[3].cpu().tolist()
        assert ids == sorted(ids) and len(set(ids)) == len(ids)
        assert all((0 <= i < len(vals) and vals[i] > 0) for i in ids)
        total_tokens += int(act[1].cpu().sum().item())
    assert total_tokens == sum(vals)


@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]
)
def test_nsa_cpu_tensor_execution(dtype):
    reference, candidate = _load_ops()
    vals = [0, 1, 7, 8, 15, 32, 63] * 10
    cpu_t = torch.tensor(vals, dtype=dtype, device="cpu")
    exp = reference(vals, cpu_t, cp_size=8, rank=3)
    act = candidate(vals, cpu_t, cp_size=8, rank=3)
    _check_outputs(act, exp, "cpu", dtype)


@pytest.mark.parametrize("iter_kind", ["tuple", "generator", "cpu_tensor"])
def test_nsa_host_iterable_types_and_output_isolation(iter_kind):
    reference, candidate = _load_ops()
    vals = [8 + ((i * 5) % 19) for i in range(65)]
    dev_t = torch.tensor(vals, dtype=torch.int32, device=cfg.device)
    orig = dev_t.clone()
    if iter_kind == "tuple":
        host_arg = tuple(vals)
    elif iter_kind == "generator":
        host_arg = (x for x in vals)
    else:
        host_arg = torch.tensor(vals, dtype=torch.int32, device="cpu")
    exp = reference(vals, dev_t.cpu(), cp_size=4, rank=2)
    act = candidate(host_arg, dev_t, cp_size=4, rank=2)
    _check_outputs(act, exp, cfg.device, torch.int32)
    act[1].fill_(-1)
    act[3].fill_(-2)
    assert torch.equal(dev_t, orig)
    assert not torch.equal(act[1], act[3])


def test_nsa_non_default_stream_execution():
    reference, candidate = _load_ops()
    vals = [1534, 161, 353, 0, 7, 65] * 11
    dev_t = torch.tensor(vals, dtype=torch.int32, device=cfg.device)
    exp = reference(vals, dev_t.cpu(), cp_size=8, rank=5)
    stream = torch_device_fn.Stream(device=dev_t.device)
    stream.wait_stream(torch_device_fn.current_stream(dev_t.device))
    with torch_device_fn.stream(stream):
        act = candidate(vals, dev_t, cp_size=8, rank=5)
    stream.synchronize()
    _check_outputs(act, exp, cfg.device, torch.int32)


@pytest.mark.parametrize(
    "bad_kind,exc_type",
    [
        ("0d", TypeError),
        ("2d", ValueError),
        ("float_or_non_tensor", TypeError),
        ("bad_cp_or_rank", ValueError),
    ],
)
def test_nsa_invalid_input_rejections(bad_kind, exc_type):
    _, candidate = _load_ops()
    if bad_kind == "0d":
        t0 = torch.tensor(8, dtype=torch.int32, device=cfg.device)
        with pytest.raises(exc_type):
            candidate([8], t0, cp_size=4, rank=0)
    elif bad_kind == "2d":
        t2 = torch.ones((2, 3), dtype=torch.int32, device=cfg.device)
        with pytest.raises(exc_type):
            candidate([1] * 6, t2, cp_size=4, rank=0)
    elif bad_kind == "float_or_non_tensor":
        tf = torch.ones((4,), dtype=torch.float32, device=cfg.device)
        with pytest.raises(exc_type):
            candidate([1] * 4, tf, cp_size=4, rank=0)
        with pytest.raises(exc_type):
            candidate([1] * 4, [1, 1, 1, 1], cp_size=4, rank=0)
    else:
        ti = torch.ones((4,), dtype=torch.int32, device=cfg.device)
        for bad_cp, bad_rk in ((0, 0), (-4, 0), (4, -1), (4, 4), (4, 7)):
            with pytest.raises(exc_type):
                candidate([1] * 4, ti, cp_size=bad_cp, rank=bad_rk)

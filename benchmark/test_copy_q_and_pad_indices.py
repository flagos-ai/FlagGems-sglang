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

"""Benchmark query copies and index padding against the original Triton op."""

import pytest
import torch

import flaggems_sglang
from flaggems_sglang.ops.copy_q_and_pad_indices import (
    copy_q_and_pad_indices as original,
)

from .cases import BenchmarkCasePlan, single_input_builder
from .op_benchmark import OpBenchmark


def _case(
    case_id,
    dims,
    layout="contiguous",
    *,
    q_stride=None,
    i_stride=None,
    q_offset=0,
    i_offset=0,
    q_pattern="random",
    q_rng=(173, 1),
    indices=("generated",),
):
    """Describe layout and index generation as (pattern, *args)."""
    n, h, d, k, _ = dims
    if q_stride is None:
        q_stride = (d, n * d, 1) if layout == "head-major" else (h * d, d, 1)
    return {
        "id": case_id,
        "dims": dims,
        "layout": layout,
        "q_stride": q_stride,
        "i_stride": k if i_stride is None else i_stride,
        "q_offset": q_offset,
        "i_offset": i_offset,
        "q_pattern": q_pattern,
        "q_rng": q_rng,
        "i_pattern": indices[0],
        "i_args": indices[1:],
    }


_SMOKE = dict(q_pattern="smoke", indices=("smoke",))
_GLM = dict(q_rng=(11, 0.25), indices=("glm_ragged",))
_TILELANG = dict(q_rng=(7, 1), indices=("tilelang",))
_HIP = dict(q_rng=(29, 1), indices=("hip_sparse",))


# Dimensions are (rows, heads, head_dim, index_width, padded_width).
CASES = (
    _case("G01", (3, 4, 512, 220, 256), i_stride=227, **_SMOKE),
    _case("G02", (7, 4, 512, 220, 256), "head-major", i_stride=227, **_SMOKE),
    _case("G03", (5, 8, 512, 520, 544), "head-major", i_stride=527, **_SMOKE),
    _case("P01", (2, 8, 512, 2051, 2176), indices=("arange", 0)),
    _case("P02", (1, 8, 512, 2112, 2176), indices=("value", 0)),
    _case("P03", (4, 8, 512, 2051, 2176), "head-major", indices=("value", 7)),
    _case("P04", (2, 8, 512, 2051, 2176), "head-major", indices=("value", 9)),
    _case("P05", (1, 8, 512, 2100, 2176), indices=("arange", 1)),
    _case("P06", (1, 8, 512, 2051, 2176), indices=("value", 7)),
    _case("P07", (2, 2, 3, 2, 4), q_pattern="arange", indices=("arange", 0)),
    _case("T01", (7, 16, 512, 2051, 2176), **_GLM),
    _case("T02", (7, 64, 512, 2051, 2176), **_GLM),
    _case("T03", (17, 64, 256, 2051, 2112), i_stride=2112, **_TILELANG),
    _case("T04", (17, 64, 576, 2051, 2112), i_stride=2112, **_TILELANG),
    _case("T05", (17, 64, 576, 2051, 2304), i_stride=2304, **_TILELANG),
    _case("T06", (437, 64, 512, 2051, 2176), "head-major"),
    _case("T07", (437, 8, 512, 2051, 2112), "head-major"),
    _case("T08", (17, 8, 512, 2051, 2112)),
    _case("T09", (17, 8, 512, 515, 576)),
    _case("T10", (17, 8, 512, 257, 320)),
    _case("T11", (5, 16, 576, 2050, 2052), **_HIP),
    _case("T12", (5, 16, 576, 2048, 2176), **_HIP),
    _case("T13", (512, 8, 576, 512, 576)),
    _case("T14", (2048, 8, 576, 2048, 2112)),
    _case("T15", (37, 8, 576, 2048, 2112)),
    _case(
        "T16",
        (1024, 8, 576, 2048, 2112),
        q_rng=(7, 1),
        indices=("ragged_tail",),
    ),
    _case("T17", (2, 1, 576, 128, 192)),
    _case("T18", (8, 16, 576, 2048, 2112)),
    _case("T19", (16, 2, 576, 128, 192), "head-major"),
    _case("T20", (32, 128, 576, 2048, 2112), "head-major"),
    _case("T21", (4, 128, 576, 2048, 2176)),
    _case("T22", (128, 128, 576, 2048, 2176), "head-major"),
    _case("T23", (148, 128, 576, 2048, 2176)),
    _case("T24", (256, 128, 576, 2048, 2176)),
    _case("T25", (256, 128, 576, 1024, 2048), indices=("arange", 0)),
    _case("T26", (64, 128, 576, 128, 192)),
    _case("T27", (128, 128, 576, 512, 576)),
    _case("T28", (1, 64, 576, 128, 192)),
    _case("T29", (32, 64, 576, 2048, 2112)),
    _case("T30", (128, 128, 576, 128, 192)),
    _case("T31", (62, 128, 576, 128, 192)),
    _case("T32", (128, 128, 576, 256, 320)),
    _case(
        "T33",
        (130, 128, 576, 2048, 2176),
        indices=("mixed", (128, 1, 1), (128, 65, 257)),
    ),
    _case(
        "T34",
        (450, 128, 576, 2048, 2176),
        indices=("mixed", (256, 128, 64, 1, 1), (256, 128, 64, 33, 49)),
    ),
    _case("T35", (2, 1, 512, 2, 4), q_pattern="ones", indices=("value", 1)),
    _case("T36", (128, 128, 576, 2048, 2112)),
    _case("T37", (12, 2, 256, 2051, 2112), indices=("qsa", 4, True)),
    _case("T38", (512, 2, 256, 2051, 2112), indices=("qsa", 4, False)),
    _case("T39", (8, 2, 256, 2051, 2112), indices=("qsa", 1, False)),
    _case("T40", (8192, 16, 576, 2048, 2176)),
    _case("T41", (64, 16, 576, 2048, 2176)),
    _case("M01", (8, 8, 512, 2051, 2112), "head-major"),
    _case("M02", (8, 8, 512, 2051, 2112)),
    _case("M03", (2048, 8, 512, 2051, 2176)),
    _case("M04", (512, 8, 512, 2051, 2176)),
    _case("M05", (384, 8, 512, 2051, 2176), "head-major"),
    _case("M06", (32, 16, 576, 2048, 2112)),
    _case("M07", (256, 16, 576, 2048, 2112)),
    _case("M08", (256, 8, 576, 2048, 2112)),
    _case("M09", (8192, 8, 576, 2048, 2112)),
    _case("M10", (2048, 16, 576, 2048, 2176)),
    _case("D01", (0, 8, 512, 2051, 2112)),
    _case("D02", (1, 1, 1, 1, 2), indices=("value", -1)),
    _case("D03", (2, 3, 33, 63, 64), "head-major"),
    _case(
        "D04",
        (9, 7, 129, 127, 128),
        layout="sliced",
        q_stride=(924, 132, 1),
        i_stride=132,
        q_offset=1,
        i_offset=1,
    ),
    _case("D05", (11, 8, 512, 64, 65), "head-major"),
    _case("D06", (17, 8, 512, 2051, 2112), i_stride=0),
    _case(
        "D07",
        (23, 9, 512, 511, 512),
        layout="strided-heads",
        q_stride=(9216, 1024, 1),
    ),
    _case(
        "D08",
        (9, 8, 512, 2051, 2176),
        layout="broadcast-rows",
        q_stride=(0, 512, 1),
        indices=("value", -1),
    ),
    _case("D09", (21, 5, 513, 2049, 2050), "head-major"),
    _case(
        "D10",
        (33, 8, 512, 2175, 2176),
        i_stride=2180,
        i_offset=1,
        indices=("extrema",),
    ),
)
_LAYOUT_CASES = tuple(
    _case(
        f"mla_n{n}_{layout}",
        (n, 96, 576, 2051, 2112),
        layout=layout,
        q_stride=stride,
        q_offset=offset,
        q_rng=(n, 1),
    )
    for n in (5, 333)
    for layout, stride, offset in (
        ("contiguous", (96 * 576, 576, 1), 0),
        ("token_strided", (128 * 576, 576, 1), 0),
        ("head_strided", (576, n * 576, 1), 0),
        ("row_unaligned", (96 * 576 + 1, 576, 1), 0),
        ("base_unaligned", (96 * 576, 576, 1), 1),
    )
)
_QSA_CASES = tuple(
    _case(
        f"qsa_b{batch}_h{heads}",
        (batch, heads, 256, 2051, 2112),
        q_rng=(0, 1),
        indices=("qsa_sorted",),
    )
    for batch in (1, 4, 16, 64, 128)
    for heads in (24, 3)
)
MORE_CASES = _LAYOUT_CASES + _QSA_CASES
CASES_BY_ID = {case["id"]: case for case in CASES + MORE_CASES}
# Empty inputs return before launching a kernel.
SHAPES = tuple(
    (*case["dims"], case["id"]) for case in CASES if case["dims"][0]
)


def _q_storage(case, dtype):
    dims = case["dims"][:3]
    stride = case["q_stride"]
    size = (
        case["q_offset"]
        + 1
        + sum((dim - 1) * s for dim, s in zip(dims, stride))
    )
    if dims[0] == 0:
        return torch.empty(0, dtype=dtype)
    pattern = case["q_pattern"]
    if pattern == "smoke":
        return (torch.arange(size) % 255 - 127).to(dtype)
    if pattern == "arange":
        return torch.arange(size, dtype=dtype)
    if pattern == "ones":
        return torch.ones(size, dtype=dtype)
    seed, scale = case["q_rng"]
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(size, dtype=dtype, generator=generator).mul_(scale)


def _index_rows(case, rows, width):
    pattern = case["i_pattern"]
    args = case["i_args"]
    cols = torch.arange(width, dtype=torch.int32)
    if pattern == "arange":
        return torch.arange(
            args[0], args[0] + rows * width, dtype=torch.int32
        ).view(rows, width)
    if pattern == "value":
        return torch.full((rows, width), args[0], dtype=torch.int32)
    if pattern == "tilelang":
        return cols.repeat(rows, 1)
    if pattern == "extrema":
        extrema = torch.tensor(
            [-(2**31), -2, -1, 0, 2**31 - 1], dtype=torch.int32
        )
        return extrema[torch.arange(rows * width) % extrema.numel()].view(
            rows, width
        )
    if pattern == "qsa_sorted":
        generator = torch.Generator().manual_seed(0)
        return torch.stack(
            [
                torch.randperm(8192, generator=generator)[:width].sort().values
                for _ in range(rows)
            ]
        ).int()
    if pattern == "generated":
        out = cols.repeat(rows, 1)
        out.add_(
            17 * torch.arange(rows, dtype=torch.int32)[:, None]
        ).remainder_(8192)
        out[:, ::19] = -1
        return out

    out = torch.full((rows, width), -1, dtype=torch.int32)
    if pattern == "glm_ragged":
        generator = torch.Generator().manual_seed(11)
        row, base = 0, 0
        for context, query in ((300, 4), (520, 3)):
            for token in range(query):
                count = 1 + (token * 97) % 257
                out[row, :count] = (
                    torch.randperm(context, generator=generator)[:count] + base
                )
                row += 1
            base += context
    elif pattern == "hip_sparse":
        generator = torch.Generator().manual_seed(29)
        for row in range(rows - 1):
            positions = torch.arange(row + 1) * 31 + 5
            out[row, positions] = torch.randint(
                0, 256, (row + 1,), generator=generator, dtype=torch.int32
            )
    elif pattern == "ragged_tail":
        generator = torch.Generator().manual_seed(7)
        count = int(width * 0.4)
        for row in range(rows):
            out[row, :count] = torch.randperm(2056, generator=generator)[
                :count
            ]
    elif pattern == "mixed":
        row = 0
        for query, context in zip(*args, strict=True):
            for token in range(query):
                count = min(width, context - query + token + 1)
                out[row, :count] = cols[:count]
                row += 1
    elif pattern == "qsa":
        window, padding = args
        generator = torch.Generator().manual_seed(23)
        for row in range(rows):
            base = (23, 2030, 3070)[row // window % 3]
            prefix = torch.randperm(base, generator=generator)[
                : width - window
            ]
            selected = torch.cat(
                (prefix, torch.arange(base, base + row % window + 1))
            )
            out[row, : selected.numel()] = selected
        if padding:
            out[-window:] = -1
            out[-window:, 0] = 0
    else:
        raise ValueError(f"Unknown Copy-Q indices pattern {pattern!r}")
    return out


def _indices_storage(case):
    n, _, _, width, _ = case["dims"]
    stride, offset = case["i_stride"], case["i_offset"]
    if n == 0:
        return torch.empty(0, dtype=torch.int32)
    rows = 1 if stride == 0 else n
    if case["i_pattern"] == "smoke":
        return torch.arange(n * stride, dtype=torch.int32).sub_(3)
    values = _index_rows(case, rows, width)
    if offset == 0 and stride in (0, width):
        return values.flatten()
    storage = torch.full((offset + rows * stride,), -1, dtype=torch.int32)
    storage.as_strided((rows, width), (stride, 1), offset).copy_(values)
    return storage


def _input_fn(case, dtype, device):
    n, h, d, k, p = case["dims"]
    q_storage = _q_storage(case, dtype).to(device)
    idx_storage = _indices_storage(case).to(device)
    q = q_storage.as_strided((n, h, d), case["q_stride"], case["q_offset"])
    indices = idx_storage.as_strided(
        (n, k), (case["i_stride"], 1), case["i_offset"]
    )
    yield q, indices, p


def _case_fn(shape, dtype):
    n, h, d, k, p, case_id = shape
    case = CASES_BY_ID[case_id]
    yield BenchmarkCasePlan(
        shape={"q": (n, h, d), "indices": (n, k)},
        params={
            "N": n,
            "H": h,
            "D": d,
            "K": k,
            "P": p,
            "layout": case["layout"],
            "q_stride": list(case["q_stride"]),
            "indices_stride": case["i_stride"],
        },
        builder_args=(case,),
    )


@pytest.mark.copy_q_and_pad_indices
def test_perf_copy_q_and_pad_indices():
    bench = OpBenchmark(
        op_name="copy_q_and_pad_indices",
        torch_op=original,
        case_fn=_case_fn,
        build_inputs_fn=single_input_builder(_input_fn),
        dtypes=[torch.bfloat16],
        shapes=SHAPES,
        more_shapes=[(*case["dims"], case["id"]) for case in MORE_CASES],
        shape_desc="N,H,D,K,P,layout",
    )
    bench.set_gems_from_module(flaggems_sglang)
    bench.run()

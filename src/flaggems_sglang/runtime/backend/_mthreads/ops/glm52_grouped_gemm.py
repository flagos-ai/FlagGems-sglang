# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Launch the isolated MP31 FP8 projections on the current MUSA stream."""

import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

__all__ = ["glm52_grouped_fp8_aot"]


@triton.jit(do_not_specialize=["rows"])
def _glm52_contig_schedule(
    indices, routes, experts, active, rows, BM: tl.constexpr,
):
    program = tl.program_id(0)
    tiles = program * 4 + tl.arange(0, 4)
    live_tiles = tiles * BM < rows
    expert = tl.load(indices + tiles * BM, live_tiles, other=-1)
    valid_expert = (expert >= 0) & (expert < 32)
    tl.store(experts + tiles, tl.where(valid_expert, expert, 0), live_tiles)
    packed_rows = tiles[:, None] * BM + tl.arange(0, BM)[None, :]
    tl.store(
        routes + packed_rows,
        tl.where(valid_expert[:, None], packed_rows, rows),
        packed_rows < rows,
    )
    if program == 0:
        tl.store(active, rows)


@triton.jit
def _glm52_masked_schedule(counts, starts, active, M: tl.constexpr, BM: tl.constexpr):
    expert = tl.program_id(0)
    local_experts = tl.arange(0, 32)
    live = tl.minimum(tl.maximum(tl.load(counts + local_experts), 0), M)
    blocks = tl.cdiv(live, BM)
    start = tl.sum(tl.where(local_experts < expert, blocks, 0), axis=0)
    own = tl.minimum(tl.maximum(tl.load(counts + expert), 0), M)
    tiles = tl.arange(0, M // BM)
    tl.store(starts + start + tiles, expert * M + tiles * BM, tiles < tl.cdiv(own, BM))
    if expert == 0:
        tl.store(active, tl.sum(blocks, axis=0))


@lru_cache(maxsize=None)
def _extension(path, name):
    spec = importlib.util.spec_from_file_location(f"_glm52_aot.{path.parent.name}.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=4096)
def _descriptor(utils, pointer, rows, width, block, fp8):
    return utils.fill_tme_descriptor(pointer, [rows, width], list(block), 1, fp8, 0)


class _Projection:
    def __init__(self, directory, variant, device):
        case = directory / variant
        manifest = json.loads((case / "manifest.json").read_text())
        compiler = json.loads((directory / "compiler.json").read_text())
        self.utils = _extension(directory / "utils.so", "musa_utils")
        self.launcher = _extension(case / "launcher.so", "__triton_launcher")
        self.grid, self.bm, self.bn = (manifest[key] for key in ("grid", "bm", "bn"))
        self.packed = tuple(manifest["packed"])
        self.tail = manifest["tail"]
        self.blocks = tuple(tuple(desc["block_size"]) for desc in manifest["descriptors"])
        self.fp8 = compiler["fp8"]
        self.module, self.function, *_ = self.utils.load_binary(
            manifest["entry"], (case / "projection.mubin").read_bytes(), self.packed[2], device
        )

    def __call__(self, a, b, *args, rows):
        k = a.shape[-1]
        expanded = []
        for tensor, block in zip((a, b), self.blocks):
            flat_rows = tensor.numel() // k
            descriptor = _descriptor(self.utils, tensor.data_ptr(), flat_rows, k, block, self.fp8)
            expanded.extend((descriptor, flat_rows, k, k, 1))
        tail = (rows if value == "rows" else value for value in self.tail)
        stream = torch.musa.current_stream().musa_stream
        self.launcher.launch(
            self.grid, 1, 1, stream, self.function, self.packed,
            None, None, None, *expanded, *args, *tail,
        )


_PROJECTIONS = {}


def glm52_grouped_fp8_aot(variant, lhs, rhs, out, schedule):
    """Write the unchanged wrapper output contract, returning whether it ran."""
    root = os.environ.get("SGLANG_FL_GLM52_GROUPED_GEMM_DIR")
    if not root:
        return False
    a, a_scale = lhs
    b, b_scale = rhs
    m, n = a.shape[-2], b.shape[-2]
    with torch.musa.device(a.device):
        device = torch.musa.current_device()
        key = (root, variant, device)
        projection = _PROJECTIONS.get(key)
        if projection is None:
            if torch.musa.is_current_stream_capturing():
                return False
            projection = _Projection(Path(root), variant, device)
            _PROJECTIONS[key] = projection
        bm = projection.bm
        buffers = {"device": a.device, "dtype": torch.int32}
        if a.ndim == 2:
            tiles = m // bm
            if tiles * (n // projection.bn) < projection.grid:
                return False
            expert_storage = triton.cdiv(tiles, 4) * 4
            scratch = torch.empty(m + expert_storage + 1, **buffers)
            routes = scratch[:m]
            experts = scratch[m:m + expert_storage]
            active = scratch[m + expert_storage:]
            _glm52_contig_schedule[(triton.cdiv(tiles, 4),)](
                schedule, routes, experts, active, m, bm, num_warps=4,
            )
            projection(a, b, a_scale, b_scale, a_scale, routes, experts, active, out, rows=m)
        else:
            slots = a.shape[0] * (m // bm)
            scratch = torch.empty(slots + 1, **buffers)
            starts, active = scratch[:slots], scratch[slots:]
            _glm52_masked_schedule[(a.shape[0],)](schedule, starts, active, m, bm, num_warps=4)
            projection(a, b, a_scale, b_scale, starts, schedule, active, out, rows=m)
    return True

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

"""Hygon DCU (gfx936) fused_mamba_state_scatter_with_mask (v0/v1 TLE)."""

import math
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_sglang.runtime import torch_device_fn

_selected_version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _selected_version not in ("v0", "v1"):
    raise ValueError(f"Invalid GET_FLAGGEMS_VERSION: {_selected_version!r}")

tle = None
if _selected_version == "v1":
    try:
        from triton.experimental.tle import language as tle
    except ImportError as error:
        raise ImportError("v1 requires Triton TLE; use v0.") from error
    if not all(
        hasattr(getattr(tle, "gpu", None), attr)
        for attr in ("set_layout", "BlockEncoding", "SlicedEncoding")
    ):
        raise ImportError("v1 requires Triton TLE GPU layout support.")

_INDEX_DTYPES = (torch.int32, torch.int64)


@lru_cache(maxsize=16)
def _supports_tle_layout(device_index: int) -> bool:
    if _selected_version != "v1" or not triton.__version__.startswith("3.6."):
        return False
    device_props = torch.cuda.get_device_properties(device_index)
    return getattr(device_props, "gcnArchName", "").split(":")[0] == "gfx936"


@triton.jit
def _scatter_kernel(
    src_ptr,
    dst_ptr,
    dst_indices_ptr,
    step_indices_ptr,
    elem_per_entry,
    num_requests,
    num_layers,
    src_stride,
    dst_stride,
    src_step_size,
    dst_req_size,
    ELEM_TILE: tl.constexpr,
    LAYER_STEPS: tl.constexpr,
    EVEN_TILE: tl.constexpr,
    USE_TLE_2D: tl.constexpr,
    REQ_CAP: tl.constexpr,
):
    """REQ_CAP>0: packed sparse compaction; USE_TLE_2D: TLE 2D 4-layer."""
    elem_start = tl.program_id(0).to(tl.int64) * ELEM_TILE
    if REQ_CAP > 0:
        layer_base = tl.program_id(1).to(tl.int64) * LAYER_STEPS
        req_offs = tl.arange(0, REQ_CAP)
        req_in = req_offs < num_requests
        steps = tl.load(step_indices_ptr + req_offs, mask=req_in, other=-1)
        dsts = tl.load(dst_indices_ptr + req_offs, mask=req_in, other=-1)
        steps, dsts = steps.to(tl.int64), dsts.to(tl.int64)
        valid = req_in & (steps >= 0) & (steps < src_step_size)
        valid = valid & (dsts >= 0) & (dsts < dst_req_size)
        valid_i32 = valid.to(tl.int32)
        num_active = tl.sum(valid_i32, axis=0)
        if num_active == 0:
            return
        packed = (req_offs.to(tl.int64) << 48) | (steps << 32) | dsts
        prefix = tl.cumsum(valid_i32, axis=0) - 1
        elem_offs = tl.arange(0, ELEM_TILE)
        cache_mod: tl.constexpr = "" if LAYER_STEPS == 1 else ".wt"
        layer_end = tl.minimum(layer_base + LAYER_STEPS, num_layers)
        for active_idx in range(0, num_active):
            is_target = valid & (prefix == active_idx)
            entry = tl.sum(tl.where(is_target, packed, 0), 0)
            req_id = entry >> 48
            step_idx, dst_slot = (entry >> 32) & 0xFFFF, entry & 0xFFFFFFFF
            src_req = (req_id * src_step_size + step_idx) * elem_per_entry
            src_base = src_ptr + src_req + elem_start
            dst_base = dst_ptr + dst_slot * elem_per_entry + elem_start
            for layer_id in range(layer_base, layer_end):
                data = tl.load(src_base + layer_id * src_stride + elem_offs)
                dst_ptrs = dst_base + layer_id * dst_stride + elem_offs
                tl.store(dst_ptrs, data, cache_modifier=cache_mod)
        return
    request_id = tl.program_id(1).to(tl.int64)
    layer_chunk = tl.program_id(2).to(tl.int64)
    step_idx = tl.load(step_indices_ptr + request_id).to(tl.int64)
    dst_slot = tl.load(dst_indices_ptr + request_id).to(tl.int64)
    valid = (step_idx >= 0) & (step_idx < src_step_size)
    if not (valid & (dst_slot >= 0) & (dst_slot < dst_req_size)):
        return
    src_req = (request_id * src_step_size + step_idx) * elem_per_entry
    src_base = src_ptr + src_req + elem_start
    dst_base = dst_ptr + dst_slot * elem_per_entry + elem_start
    if USE_TLE_2D:
        layout: tl.constexpr = tle.gpu.BlockEncoding(
            (1, 8), (1, 64), (4, ELEM_TILE // 512), (1, 0)
        )
        layer_offs = tle.gpu.set_layout(
            tl.arange(0, 4), tle.gpu.SlicedEncoding(1, layout)
        ).to(tl.int64)
        elem_offs = tle.gpu.set_layout(
            tl.arange(0, ELEM_TILE), tle.gpu.SlicedEncoding(0, layout)
        )
        layer_ids = layer_chunk * 4 + layer_offs
        src_col = src_base + layer_ids[:, None] * src_stride
        dst_col = dst_base + layer_ids[:, None] * dst_stride
        src_ptrs = src_col + elem_offs[None, :]
        dst_ptrs = dst_col + elem_offs[None, :]
        layer_mask = None if EVEN_TILE else (layer_ids < num_layers)[:, None]
        data = tl.load(src_ptrs, mask=layer_mask)
        tl.store(dst_ptrs, data, mask=layer_mask)
    else:
        elem_offs = tl.arange(0, ELEM_TILE)
        mask = None if EVEN_TILE else elem_offs < elem_per_entry - elem_start
        layer_base = layer_chunk * LAYER_STEPS
        if LAYER_STEPS == 1:
            src_ptrs = src_base + layer_base * src_stride + elem_offs
            dst_ptrs = dst_base + layer_base * dst_stride + elem_offs
            tl.store(dst_ptrs, tl.load(src_ptrs, mask=mask), mask=mask)
        else:
            layer_end = tl.minimum(layer_base + LAYER_STEPS, num_layers)
            for layer_id in range(layer_base, layer_end):
                src_ptrs = src_base + layer_id * src_stride + elem_offs
                dst_ptrs = dst_base + layer_id * dst_stride + elem_offs
                data = tl.load(src_ptrs, mask=mask)
                tl.store(dst_ptrs, data, mask=mask, cache_modifier=".wt")


@lru_cache(maxsize=256)
def _select_launch_plan(
    elem_per_entry: int,
    elem_bytes: int,
    num_requests: int,
    num_layers: int,
    is_sparse: bool,
    allow_tle: bool,
    pack_cap: int,
):
    """Return (elem_tile, layer_steps, num_warps, use_tle_2d, req_cap)."""
    if allow_tle and num_layers >= 4:
        if is_sparse and pack_cap:
            if elem_bytes == 4 and elem_per_entry >= 65536:
                if elem_per_entry % 2048 == 0:
                    return 2048, 6, 8, False, pack_cap
            elif elem_bytes == 2 and elem_per_entry % 1024 == 0:
                return 1024, 1, 2, False, pack_cap
        elif not is_sparse and elem_bytes == 2 and num_layers >= 32:
            total_elems = num_requests * elem_per_entry
            if total_elems >= 49152 and elem_per_entry % 512 == 0:
                even_l4 = num_layers % 4 == 0 and elem_per_entry % 1024 == 0
                if even_l4 and total_elems < 294912:
                    return 1024, 1, 8, True, 0
                if elem_per_entry >= 9216:
                    return 512, 1, 4, True, 0
    wave_elems = 64 * max(1, 16 // elem_bytes)
    narrow_half = elem_bytes <= 2 and 8192 <= elem_per_entry < 24576
    warps_order = (2,) if narrow_half else (16, 8, 4, 2)
    max_tile = (4 if num_requests == 1 else 8) * wave_elems
    padded = triton.next_power_of_2(elem_per_entry)
    elem_tile = min(max_tile, max(wave_elems, padded))
    num_warps = max(2, min(4, elem_tile // wave_elems))
    for warps in warps_order:
        if elem_per_entry % (warps * wave_elems) == 0:
            num_warps, elem_tile = warps, warps * wave_elems
            break
    elem_blocks = triton.cdiv(elem_per_entry, elem_tile)
    if num_requests == 1 and not is_sparse and num_warps > 4:
        if elem_blocks * num_layers < 640:
            num_warps, elem_tile = 4, 4 * wave_elems
            elem_blocks = triton.cdiv(elem_per_entry, elem_tile)
    workgroups = elem_blocks * num_requests * num_layers
    wg_limit = 512 if is_sparse else 4096
    dense_fp32 = not is_sparse and elem_bytes >= 4
    if num_layers <= 1 or dense_fp32 or workgroups <= wg_limit:
        layer_steps = 1
    elif is_sparse:
        min_chunks = 2 if elem_blocks < 80 else 1
        chunks = max(triton.cdiv(64, elem_blocks), min_chunks)
        layer_steps = triton.cdiv(num_layers, min(num_layers, chunks))
    else:
        chunks = max(1, num_layers // triton.cdiv(workgroups, 4096))
        layer_steps = triton.cdiv(num_layers, chunks)
    return elem_tile, layer_steps, num_warps, False, 0


def fused_mamba_state_scatter_with_mask(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
) -> None:
    """Commit accepted draft states to ``dst`` in place; return ``None``."""
    dst_shape, src_shape = dst.shape, src.shape
    dst_slots, step_slots = dst_indices_raw, step_indices_raw
    if len(dst_shape) < 2 or len(src_shape) < 3:
        raise ValueError("dst must have rank >= 2 and src rank >= 3")
    if dst_shape[0] != src_shape[0] or dst_shape[2:] != src_shape[3:]:
        raise ValueError("dst and src layer or state dimensions mismatch")
    if dst_slots.ndim != 1 or step_slots.ndim != 1:
        raise ValueError("indices must be 1D")
    if dst_slots.shape[0] != step_slots.shape[0]:
        raise ValueError("indices length mismatch")
    device = dst.device
    same_dev = src.device == device and dst_slots.device == device
    if device.type == "cpu" or not (same_dev and step_slots.device == device):
        raise ValueError("all tensors must be on the same accelerator device")
    if not (dst.is_contiguous() and src.is_contiguous()):
        raise ValueError("dst and src tensors must be contiguous")
    dst_dtype, step_dtype = dst_slots.dtype, step_slots.dtype
    if dst_dtype not in _INDEX_DTYPES or step_dtype not in _INDEX_DTYPES:
        raise ValueError("indices must have dtype int32 or int64")
    num_layers, dst_req_size = dst_shape[0], dst_shape[1]
    src_req_size, src_step_size = src_shape[1], src_shape[2]
    num_requests = min(step_slots.shape[0], src_req_size)
    if not (num_requests and dst.numel() and src.numel()):
        return
    elem_per_entry = math.prod(dst_shape[2:])
    prev_device = torch_device_fn.current_device()
    target_device = prev_device if device.index is None else device.index
    allow_tle = src.dtype == dst.dtype and _supports_tle_layout(target_device)
    can_pack = 2 <= num_requests <= 64 and src_step_size <= 65536
    can_pack = can_pack and dst_req_size < (1 << 32)
    pack_cap = max(16, triton.next_power_of_2(num_requests)) if can_pack else 0
    plan = _select_launch_plan(
        elem_per_entry,
        max(src.element_size(), dst.element_size()),
        num_requests,
        num_layers,
        dst_dtype != torch.int32,
        allow_tle,
        pack_cap,
    )
    elem_tile, layer_steps, num_warps, use_tle_2d, req_cap = plan
    elem_blocks = triton.cdiv(elem_per_entry, elem_tile)
    layer_chunks = triton.cdiv(num_layers, 4 if use_tle_2d else layer_steps)
    grid = (elem_blocks, num_requests, layer_chunks)
    if req_cap:
        grid = (elem_blocks, layer_chunks)
    tile_rem = num_layers % 4 if use_tle_2d else elem_per_entry % elem_tile
    switch_device = device.index is not None and prev_device != device.index
    if switch_device:
        torch_device_fn.set_device(device.index)
    try:
        _scatter_kernel[grid](
            src,
            dst,
            dst_slots.contiguous(),
            step_slots.contiguous(),
            elem_per_entry,
            num_requests,
            num_layers,
            src_req_size * src_step_size * elem_per_entry,
            dst_req_size * elem_per_entry,
            src_step_size,
            dst_req_size,
            ELEM_TILE=elem_tile,
            LAYER_STEPS=layer_steps,
            EVEN_TILE=tile_rem == 0,
            USE_TLE_2D=use_tle_2d,
            REQ_CAP=req_cap,
            num_warps=num_warps,
        )
    finally:
        if switch_device:
            torch_device_fn.set_device(prev_device)


__all__ = ["fused_mamba_state_scatter_with_mask"]

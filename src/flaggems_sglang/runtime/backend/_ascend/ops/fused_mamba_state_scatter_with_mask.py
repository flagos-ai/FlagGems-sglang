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

"""Ascend fused Mamba state scatter with mask (v0 Triton / v1 TLE)."""

import math
import os
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

_VERSION = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(f"Unsupported GET_FLAGGEMS_VERSION: {_VERSION!r}")
_USE_TLE = _VERSION == "v1"
if _USE_TLE:
    import triton.experimental.tle.language as tle
    from triton.experimental.tle.language import dsa as tle_dsa
else:
    tle = tle_dsa = SimpleNamespace(load=tl.load, pipeline=tl.range)

_DEVICE_PROPS = triton.runtime.driver.active.utils.get_device_properties(0)
_NUM_CORES = int(_DEVICE_PROPS.get("num_vectorcore") or 40)
_MIN_BLOCK, _MAX_BLOCK = 16, 32768
_TILE_BYTES_SAME, _TILE_BYTES_CAST = 32768, 16384


@triton.jit
def _fused_mamba_state_scatter_kernel(
    src_ptr,
    dst_ptr,
    dst_indices_ptr,
    step_indices_ptr,
    req_limit,
    num_layers,
    elem_per_entry,
    src_req_size,
    src_step_size,
    dst_req_size,
    dst_idx_stride,
    step_idx_stride,
    BLOCK_SIZE: tl.constexpr,
    SECONDARY_BLOCK: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    USE_TLE: tl.constexpr,
    USE_PIPELINE: tl.constexpr,
):
    """Balanced multi-core scatter supporting v0 Triton and v1 TLE."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    core_id = tl.program_id(0).to(tl.int64)
    grid_size = tl.num_programs(0).to(tl.int64)
    entry_elems = zero_i64 + elem_per_entry
    src_req_stride = (zero_i64 + src_step_size) * entry_elems
    src_layer_stride = (zero_i64 + src_req_size) * src_req_stride
    dst_layer_stride = (zero_i64 + dst_req_size) * entry_elems

    elem_offsets = tl.arange(0, BLOCK_SIZE)
    if SECONDARY_BLOCK > 0:
        secondary_offsets = BLOCK_SIZE + tl.arange(0, SECONDARY_BLOCK)
        chunks_per_entry = zero_i64 + 1
    else:
        chunks_per_entry = (entry_elems + BLOCK_SIZE - 1) // BLOCK_SIZE
    full_chunks = chunks_per_entry - 1 if HAS_TAIL else chunks_per_entry
    if HAS_TAIL:
        tail_elems = elem_per_entry - full_chunks.to(tl.int32) * BLOCK_SIZE
        tail_mask = elem_offsets < tail_elems

    tasks_per_req = (zero_i64 + num_layers) * chunks_per_entry
    base_tasks = tasks_per_req // grid_size
    extra_tasks = tasks_per_req - base_tasks * grid_size
    core_offset = zero_i64

    for req_idx in range(0, req_limit):
        req_pos = zero_i64 + req_idx
        step_idx = tl.load(step_indices_ptr + req_pos * step_idx_stride)
        step_idx = step_idx.to(tl.int64)
        if (step_idx >= 0) & (step_idx < src_step_size):
            dst_slot = tl.load(dst_indices_ptr + req_pos * dst_idx_stride)
            dst_slot = dst_slot.to(tl.int64)
            if (dst_slot >= 0) & (dst_slot < dst_req_size):
                core_rank = core_id + core_offset
                core_rank -= tl.where(core_rank >= grid_size, grid_size, 0)
                task_start = core_rank * base_tasks + tl.minimum(
                    core_rank, extra_tasks
                )
                task_end = (
                    task_start
                    + base_tasks
                    + tl.where(core_rank < extra_tasks, 1, 0)
                )
                src_req = (
                    src_ptr + req_pos * src_req_stride + step_idx * entry_elems
                )
                dst_req = dst_ptr + dst_slot * entry_elems
                if SECONDARY_BLOCK > 0:
                    for layer_idx in range(task_start, task_end):
                        src_row = src_req + layer_idx * src_layer_stride
                        dst_row = dst_req + layer_idx * dst_layer_stride
                        first_chunk = tle.load(
                            src_row + elem_offsets, is_async=True
                        )
                        second_chunk = tle.load(
                            src_row + secondary_offsets, is_async=True
                        )
                        tl.store(dst_row + elem_offsets, first_chunk)
                        tl.store(dst_row + secondary_offsets, second_chunk)
                else:
                    layer_start = task_start // chunks_per_entry
                    layer_end = (
                        task_end + chunks_per_entry - 1
                    ) // chunks_per_entry
                    for layer_idx in range(layer_start, layer_end):
                        src_row = src_req + layer_idx * src_layer_stride
                        dst_row = dst_req + layer_idx * dst_layer_stride
                        layer_base = layer_idx * chunks_per_entry
                        chunk_start = tl.maximum(task_start - layer_base, 0)
                        chunk_end = tl.minimum(
                            task_end - layer_base, chunks_per_entry
                        )
                        full_end = tl.minimum(chunk_end, full_chunks)
                        if USE_PIPELINE:
                            for chunk_idx in tle_dsa.pipeline(
                                chunk_start, full_end, num_stages=2
                            ):
                                offset = chunk_idx * BLOCK_SIZE + elem_offsets
                                tl.store(
                                    dst_row + offset,
                                    tle.load(src_row + offset, is_async=True),
                                )
                        else:
                            for chunk_idx in range(chunk_start, full_end):
                                offset = chunk_idx * BLOCK_SIZE + elem_offsets
                                src_tile = src_row + offset
                                chunk_values = (
                                    tle.load(src_tile, is_async=True)
                                    if USE_TLE
                                    else tl.load(src_tile)
                                )
                                tl.store(dst_row + offset, chunk_values)
                        if HAS_TAIL:
                            if chunk_end == chunks_per_entry:
                                offset = (
                                    full_chunks * BLOCK_SIZE + elem_offsets
                                )
                                src_tile = src_row + offset
                                tail_values = (
                                    tle.load(
                                        src_tile, mask=tail_mask, is_async=True
                                    )
                                    if USE_TLE
                                    else tl.load(
                                        src_tile, mask=tail_mask, other=0
                                    )
                                )
                                tl.store(
                                    dst_row + offset,
                                    tail_values,
                                    mask=tail_mask,
                                )
                core_offset += extra_tasks
                core_offset -= tl.where(core_offset >= grid_size, grid_size, 0)


def _validate_inputs(dst, src, dst_indices, step_indices) -> None:
    if dst.ndim < 2 or src.ndim < 3:
        raise ValueError("dst must have rank >= 2 and src rank >= 3")
    if dst.shape[0] != src.shape[0] or dst.shape[2:] != src.shape[3:]:
        raise ValueError("dst and src layer or state shape mismatch")
    if (
        dst_indices.ndim != 1
        or step_indices.ndim != 1
        or dst_indices.numel() != step_indices.numel()
    ):
        raise ValueError("indices must be 1D with matching length")
    dst_device = dst.device
    if (
        dst_device.type == "cpu"
        or src.device != dst_device
        or dst_indices.device != dst_device
        or step_indices.device != dst_device
    ):
        raise ValueError("all tensors must be on the same accelerator")
    if not dst.is_contiguous() or not src.is_contiguous():
        raise ValueError("dst and src tensors must be contiguous")
    valid_dtypes = (torch.int32, torch.int64)
    if (
        dst_indices.dtype not in valid_dtypes
        or step_indices.dtype not in valid_dtypes
    ):
        raise ValueError("indices must have dtype int32 or int64")


def _select_blocks(elem_per_entry, elem_bytes, same_dtype):
    tile_bytes = _TILE_BYTES_SAME if same_dtype else _TILE_BYTES_CAST
    max_block = min(_MAX_BLOCK, max(_MIN_BLOCK, tile_bytes // elem_bytes))
    if elem_per_entry <= max_block:
        return max(_MIN_BLOCK, triton.next_power_of_2(elem_per_entry)), 0
    if _USE_TLE and same_dtype and elem_per_entry <= max_block * 2:
        secondary = elem_per_entry - max_block
        if secondary >= _MIN_BLOCK and (secondary & (secondary - 1)) == 0:
            return max_block, secondary
    return max_block, 0


def fused_mamba_state_scatter_with_mask(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
):
    """Commit accepted draft states to ``dst`` in place; return ``None``."""
    _validate_inputs(dst, src, dst_indices_raw, step_indices_raw)
    req_limit = min(step_indices_raw.numel(), src.shape[1])
    if req_limit == 0 or dst.numel() == 0 or src.numel() == 0:
        return

    num_layers = dst.shape[0]
    elem_per_entry = math.prod(dst.shape[2:])
    same_dtype = dst.dtype is src.dtype
    elem_bytes = max(dst.element_size(), src.element_size())
    block_size, secondary_block = _select_blocks(
        elem_per_entry, elem_bytes, same_dtype
    )
    chunks_per_entry = (
        1
        if secondary_block
        else (elem_per_entry + block_size - 1) // block_size
    )
    tasks_per_req = num_layers * chunks_per_entry
    grid_size = min(req_limit * tasks_per_req, _NUM_CORES)
    has_tail = not secondary_block and elem_per_entry % block_size != 0
    use_pipeline = (
        _USE_TLE and not secondary_block and tasks_per_req >= grid_size
    )

    _fused_mamba_state_scatter_kernel[(grid_size,)](
        src,
        dst,
        dst_indices_raw,
        step_indices_raw,
        req_limit,
        num_layers,
        elem_per_entry,
        src.shape[1],
        src.shape[2],
        dst.shape[1],
        dst_indices_raw.stride(0),
        step_indices_raw.stride(0),
        BLOCK_SIZE=block_size,
        SECONDARY_BLOCK=secondary_block,
        HAS_TAIL=has_tail,
        USE_TLE=_USE_TLE,
        USE_PIPELINE=use_pipeline,
        multibuffer=True,
    )


__all__ = ["fused_mamba_state_scatter_with_mask"]

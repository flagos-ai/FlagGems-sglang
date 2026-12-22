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

"""Ascend sequence-length expansion: Triton v0 and TLE GatherMask v1."""

import operator
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

_PREFIX_WIDTH = tl.constexpr(4096)
_V0_ROWS = tl.constexpr(64)
_V0_TILE = tl.constexpr(512)
_V0_SCAN_STEPS = tl.constexpr(_V0_ROWS.value.bit_length() - 1)
_V1_TILE = tl.constexpr(2048)
_V1_SEGMENT = tl.constexpr(16)

_VERSION = os.getenv("GET_FLAGGEMS_VERSION", "v1")
if _VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_VERSION!r}"
    )


@triton.jit
def _prefix_offset(q_lens, first_row, capacity, prefix_rows):

    offset = tl.full((), 0, capacity.dtype)
    lanes = tl.arange(0, _PREFIX_WIDTH)
    for start in tl.range(0, first_row, prefix_rows):
        row = start + lanes
        end = tl.minimum(start + prefix_rows, first_row)
        lengths = tl.load(q_lens + row, mask=row < end, other=0).to(
            capacity.dtype
        )
        offset += tl.minimum(tl.sum(lengths, 0), capacity - offset)
    return offset


@triton.jit
def _gather_int(values, index):

    # Ascend VGather transports integer bits through fp32 operands.
    low = tl.gather(values.to(tl.int32).to(tl.float32, bitcast=True), index, 0)
    low = low.to(tl.int32, bitcast=True)
    if values.dtype == tl.int64:
        high = (values >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        high = tl.gather(high, index, 0).to(tl.int32, bitcast=True)

        # Zero-extend the low word before rebuilding the int64 value.
        gathered = (high.to(tl.int64) << 32) | (low.to(tl.int64) & 0xFFFFFFFF)
    else:
        gathered = low
    return gathered


_RUNTIME_ARGS = [
    "q_lens",
    "kv_lens",
    "out",
    "num_requests",
    "capacity",
    "group_rows",
    "prefix_rows",
]


@triton.jit(do_not_specialize=[*_RUNTIME_ARGS, "groups_per_worker"])
def _seqlens_expand_triton_v0(
    q_lens,
    kv_lens,
    out,
    num_requests,
    capacity,
    group_rows,
    prefix_rows,
    groups_per_worker,
):

    lanes = tl.arange(0, _V0_ROWS)
    offsets = tl.arange(0, _V0_TILE)
    groups = tl.cdiv(num_requests, group_rows)

    begin = tl.program_id(0) * groups_per_worker
    stop = tl.minimum(begin + groups_per_worker, groups)
    base = _prefix_offset(q_lens, begin * group_rows, capacity, prefix_rows)

    for group in tl.range(begin, stop):
        first = group * group_rows
        row = first + lanes
        active = (lanes < group_rows) & (row < num_requests)
        lengths = tl.load(q_lens + row, mask=active, other=0).to(
            capacity.dtype
        )
        kv_lengths = tl.load(kv_lens + row, mask=active, other=0)

        row_ends = lengths
        for k in tl.static_range(_V0_SCAN_STEPS):
            stride = 1 << k
            left = _gather_int(row_ends, tl.maximum(lanes - stride, 0))
            row_ends = row_ends + tl.where(lanes >= stride, left, 0)

        size = tl.sum(lengths, 0)
        write_size = tl.minimum(size, capacity - base)

        tile_count = tl.cdiv(write_size.to(tl.int64), _V0_TILE)
        for tile in tl.range(tl.program_id(1), tile_count, tl.num_programs(1)):
            token = tile.to(capacity.dtype) * _V0_TILE + offsets
            row_in_group = tl.full((_V0_TILE,), 0, tl.int32)

            step = group_rows // 2
            while step > 0:
                probe = row_in_group + step
                end = _gather_int(row_ends, probe - 1)
                row_in_group = tl.where(token >= end, probe, row_in_group)
                step //= 2

            # Clamp KV first to avoid int32 underflow for negative KV lengths.
            row_value_bias = _gather_int(
                tl.maximum(kv_lengths, 0) - row_ends + 1, row_in_group
            )
            values = tl.maximum(row_value_bias + token, 0)
            tl.store(out + base + token, values, mask=token < write_size)
        base += write_size


if _VERSION == "v1":
    import triton.experimental.tle.language.dsa as dsa
    import triton.experimental.tle.language.raw as tle_raw

    _ASCEND_CMP_GT = tl.constexpr(1)
    _GATHER_COUNTER_MODE = tl.constexpr(True)
    _GATHER_REPEAT_TIMES = tl.constexpr(1)
    _GATHER_SRC_BLK_STRIDE = tl.constexpr(1)
    _GATHER_SRC_REP_STRIDE = tl.constexpr(8)
    _GATHER_PAT_REP_STRIDE = tl.constexpr(1)

    @triton.jit
    def _tle_gt_zero_mask(remaining_in_row, mask_dst):

        return tle_raw.call(
            "ascend_compare_scalar",
            tl.reshape(remaining_in_row, (_V1_TILE,)).to(tl.float32),
            0.0,
            _ASCEND_CMP_GT,
            _V1_TILE,
            out=mask_dst,
        )

    @triton.jit
    def _tle_compact_i32(values, mask, packed_dst, count_dst):

        packed, _ = tle_raw.call(
            "ascend_gather_mask_custom_pattern",
            tl.reshape(values, (_V1_TILE,)).to(tl.int32),
            mask,
            _GATHER_COUNTER_MODE,
            _V1_TILE,
            _GATHER_SRC_BLK_STRIDE,
            _GATHER_REPEAT_TIMES,
            _GATHER_SRC_REP_STRIDE,
            _GATHER_PAT_REP_STRIDE,
            out=[packed_dst, count_dst],
        )
        return packed

    @triton.jit(
        do_not_specialize=[*_RUNTIME_ARGS, "pitch_shift", "groups_per_worker"]
    )
    def _seqlens_expand_triton_v1(
        q_lens,
        kv_lens,
        out,
        num_requests,
        capacity,
        group_rows,
        prefix_rows,
        groups_per_worker,
        pitch_shift,
    ):

        rows = tl.arange(0, _V1_TILE // _V1_SEGMENT)
        offsets = tl.arange(0, _V1_TILE)
        segments = tl.arange(0, _V1_TILE // _V1_SEGMENT) * _V1_SEGMENT
        columns = tl.arange(0, _V1_SEGMENT)
        pitch = tl.full((), 1, capacity.dtype) << pitch_shift

        mask_dst = dsa.to_tensor(
            dsa.alloc([_V1_TILE // 32], tl.uint32, dsa.ascend.UB)
        )
        packed_dst = dsa.to_tensor(
            dsa.alloc([_V1_TILE], tl.int32, dsa.ascend.UB)
        )
        count_dst = dsa.to_tensor(dsa.alloc([1], tl.int64, dsa.ascend.UB))

        begin = tl.program_id(0) * groups_per_worker * group_rows
        stop = tl.minimum(begin + groups_per_worker * group_rows, num_requests)
        base = _prefix_offset(q_lens, begin, capacity, prefix_rows)

        for first in tl.range(begin, stop, group_rows):
            row = first + rows
            active = (rows < group_rows) & (row < num_requests)
            lengths = tl.load(q_lens + row, mask=active, other=0).to(
                capacity.dtype
            )
            kv_lengths = tl.load(kv_lens + row, mask=active, other=0)
            starts = tl.maximum(kv_lengths, 0) - lengths + 1
            size = tl.sum(lengths, 0)
            write_size = tl.minimum(size, capacity - base)

            tile_count = tl.cdiv(write_size.to(tl.int64), _V1_TILE)
            for tile in tl.range(
                tl.program_id(1), tile_count, tl.num_programs(1)
            ):
                start = tile.to(capacity.dtype) * _V1_TILE
                padded_position = start + segments
                row_in_group = (padded_position >> pitch_shift).to(tl.int32)
                col_in_row = (padded_position & (pitch - 1))[
                    :, None
                ] + columns[None, :]

                remaining_in_row = (
                    _gather_int(lengths, row_in_group)[:, None] - col_in_row
                )
                values = tl.maximum(
                    _gather_int(starts, row_in_group)[:, None] + col_in_row, 0
                )

                mask = _tle_gt_zero_mask(remaining_in_row, mask_dst)
                packed = _tle_compact_i32(values, mask, packed_dst, count_dst)
                count = tl.minimum(write_size - start, _V1_TILE)
                tl.store(
                    out + base + start + offsets, packed, mask=offsets < count
                )
            base += write_size


@lru_cache(maxsize=None)
def _vector_core_count(device_index):

    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(
            device_index
        )
    except (AttributeError, RuntimeError):
        return 40
    return properties.get("num_vectorcore") or 40


def seqlens_expand_triton(extend_seq_lens, seq_lens, total_len, max_q_len):
    """Expand nonnegative query lengths; total_len is their sum.

    Inputs are equal-length int32 vectors. max_q_len bounds each query.
    """

    if extend_seq_lens.device != seq_lens.device:
        raise ValueError(
            "extend_seq_lens and seq_lens must be on the same device"
        )
    device = extend_seq_lens.device
    if device.type != "npu":
        raise ValueError("seqlens_expand_triton requires NPU inputs")
    if extend_seq_lens.dtype != torch.int32 or seq_lens.dtype != torch.int32:
        raise TypeError("extend_seq_lens and seq_lens must both be int32")
    if extend_seq_lens.ndim != 1 or extend_seq_lens.shape != seq_lens.shape:
        raise ValueError(
            "extend_seq_lens and seq_lens must be vectors of equal length"
        )

    total_len = operator.index(total_len)
    max_q_len = operator.index(max_q_len)
    num_requests = extend_seq_lens.numel()
    if total_len < 0 or max_q_len < 0:
        raise ValueError("capacity and max_q_len must be nonnegative")
    if num_requests > 2**31 - 1:
        raise ValueError("batch size exceeds the int32 row index range")

    out = torch.empty(total_len, dtype=torch.int32, device=device)
    if not num_requests or not total_len or not max_q_len:
        return out
    q_lens, kv_lens = extend_seq_lens.contiguous(), seq_lens.contiguous()
    pitch = triton.next_power_of_2(max_q_len)
    device_index = (
        device.index
        if device.index is not None
        else torch.npu.current_device()
    )
    cores = _vector_core_count(device_index)

    if _VERSION == "v0":
        kernel, tile_size, row_limit = (
            _seqlens_expand_triton_v0,
            _V0_TILE.value,
            _V0_ROWS.value,
        )

        worker_limit = cores + 24 if pitch >= tile_size else cores
        layout = ()
    else:
        kernel, tile_size = _seqlens_expand_triton_v1, _V1_TILE.value
        row_limit = tile_size // _V1_SEGMENT.value

        # Each 16-element segment must stay within one request.
        pitch = max(_V1_SEGMENT.value, pitch)
        worker_limit = cores
        layout = (pitch.bit_length() - 1,)

    padded_requests = triton.next_power_of_2(num_requests)
    group_rows = min(row_limit, padded_requests, max(1, tile_size // pitch))
    group_count = triton.cdiv(num_requests, group_rows)
    groups_per_worker = triton.cdiv(group_count, worker_limit)
    group_workers = triton.cdiv(group_count, groups_per_worker)

    tile_workers = min(
        triton.cdiv(group_rows * pitch, tile_size),
        triton.cdiv(cores, group_workers),
        65535 // group_workers,
    )

    # Bound each prefix reduction to the int32 range.
    prefix_rows = max(1, min(_PREFIX_WIDTH.value, (2**31 - 1) // max_q_len))

    kernel[(group_workers, tile_workers)](
        q_lens,
        kv_lens,
        out,
        num_requests,
        total_len,
        group_rows,
        prefix_rows,
        groups_per_worker,
        *layout,
        num_warps=4,
        num_stages=1,
    )
    return out


__all__ = ["seqlens_expand_triton"]

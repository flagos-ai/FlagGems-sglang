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

"""Ascend implementation of in-place add + RMSNorm."""

import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_sglang.ops.triton_add_rmsnorm_ import _validate_inputs
from flaggems_sglang.ops.triton_add_rmsnorm_ import (
    triton_add_rmsnorm_ as triton_baseline,
)

__all__ = ["triton_add_rmsnorm_"]


@triton.jit
def _add_rmsnorm_persistent(
    input_ptr,
    residual_ptr,
    weight_ptr,
    ROW_COUNT: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    PROGRAM_COUNT: tl.constexpr,
):
    column_offsets = tl.arange(0, BLOCK_COLS)
    weight = tl.load(
        weight_ptr + column_offsets, column_offsets < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    for row_index in tl.range(tl.program_id(0), ROW_COUNT, PROGRAM_COUNT):
        offsets = row_index * HIDDEN_SIZE + column_offsets
        input_values = tl.load(
            input_ptr + offsets, column_offsets < HIDDEN_SIZE, other=0
        ).to(tl.float32)
        residual = tl.load(
            residual_ptr + offsets, column_offsets < HIDDEN_SIZE, other=0
        ).to(tl.float32)
        residual_sum = input_values + residual
        inverse_rms = tl.rsqrt(
            tl.sum(residual_sum * residual_sum, 0) / HIDDEN_SIZE + EPS
        )
        tl.store(
            residual_ptr + offsets, residual_sum, column_offsets < HIDDEN_SIZE
        )
        tl.store(
            input_ptr + offsets,
            (residual_sum * inverse_rms) * weight,
            column_offsets < HIDDEN_SIZE,
        )


@triton.jit
def _rmsnorm_gpu_small(
    input_ptr,
    residual_ptr,
    weight_ptr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    column_offsets = tl.arange(0, BLOCK_COLS)
    row_index = tl.program_id(0)
    input_values = tl.load(
        input_ptr + row_index * HIDDEN_SIZE + column_offsets,
        column_offsets < HIDDEN_SIZE,
        other=0,
    ).to(tl.float32)
    residual_values = tl.load(
        residual_ptr + row_index * HIDDEN_SIZE + column_offsets,
        column_offsets < HIDDEN_SIZE,
        other=0,
    ).to(tl.float32)
    residual_sum = input_values + residual_values
    inverse_rms = tl.rsqrt(
        tl.sum(residual_sum * residual_sum, 0) / HIDDEN_SIZE + EPS
    )
    normalized = residual_sum * inverse_rms
    weight = tl.load(
        weight_ptr + column_offsets, column_offsets < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    output = normalized * weight
    tl.store(
        residual_ptr + row_index * HIDDEN_SIZE + column_offsets,
        residual_sum,
        column_offsets < HIDDEN_SIZE,
    )
    tl.store(
        input_ptr + row_index * HIDDEN_SIZE + column_offsets,
        output,
        column_offsets < HIDDEN_SIZE,
    )


def _get_version(
    input_tensor: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> str:
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v2")
    if version not in ("v0", "v1", "v2"):
        raise ValueError(f"Unknown GET_FLAGGEMS_VERSION: {version}")
    _validate_inputs(input_tensor, residual, weight)
    return version


@triton.jit
def _rmsnorm_tle_dsa(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_count,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    PROGRAM_COUNT: tl.constexpr,
):
    column_offsets = tl.arange(0, BLOCK_COLS)
    weight_buffer = tle.dsa.alloc(
        [BLOCK_COLS], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    input_buffer = tle.dsa.alloc(
        [BLOCK_COLS], input_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    residual_buffer = tle.dsa.alloc(
        [BLOCK_COLS], residual_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    tle.dsa.copy(weight_ptr + column_offsets, weight_buffer, [HIDDEN_SIZE])
    weight = tl.where(
        column_offsets < HIDDEN_SIZE, tle.dsa.to_tensor(weight_buffer), 0
    ).to(tl.float32)
    for row_index in tl.range(tl.program_id(0), row_count, PROGRAM_COUNT):
        tle.dsa.copy(
            input_ptr + row_index * HIDDEN_SIZE + column_offsets,
            input_buffer,
            [HIDDEN_SIZE],
        )
        tle.dsa.copy(
            residual_ptr + row_index * HIDDEN_SIZE + column_offsets,
            residual_buffer,
            [HIDDEN_SIZE],
        )
        input_values = tl.where(
            column_offsets < HIDDEN_SIZE, tle.dsa.to_tensor(input_buffer), 0
        ).to(tl.float32)
        residual_values = tl.where(
            column_offsets < HIDDEN_SIZE, tle.dsa.to_tensor(residual_buffer), 0
        ).to(tl.float32)
        residual_sum = input_values + residual_values
        inverse_rms = tl.rsqrt(
            tl.sum(residual_sum * residual_sum, 0) / HIDDEN_SIZE + EPS
        )
        tl.store(
            residual_ptr + row_index * HIDDEN_SIZE + column_offsets,
            residual_sum,
            column_offsets < HIDDEN_SIZE,
        )
        tl.store(
            input_ptr + row_index * HIDDEN_SIZE + column_offsets,
            (residual_sum * inverse_rms) * weight,
            column_offsets < HIDDEN_SIZE,
        )


@triton.jit
def _rmsnorm_tle_dsa_rows(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_count,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    PROGRAM_COUNT: tl.constexpr,
):
    column_offsets = tl.arange(0, BLOCK_COLS)
    tile_row_offsets = tl.arange(0, BLOCK_ROWS)
    weight_buffer = tle.dsa.alloc(
        [BLOCK_COLS], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    input_buffer = tle.dsa.alloc(
        [BLOCK_ROWS, BLOCK_COLS], input_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    residual_buffer = tle.dsa.alloc(
        [BLOCK_ROWS, BLOCK_COLS],
        residual_ptr.dtype.element_ty,
        tle.dsa.ascend.UB,
    )
    tle.dsa.copy(weight_ptr + column_offsets, weight_buffer, [HIDDEN_SIZE])
    weight = tl.where(
        column_offsets < HIDDEN_SIZE, tle.dsa.to_tensor(weight_buffer), 0
    ).to(tl.float32)
    for first_row in tl.range(
        tl.program_id(0) * BLOCK_ROWS, row_count, PROGRAM_COUNT * BLOCK_ROWS
    ):
        row_offsets = first_row + tile_row_offsets
        offsets = row_offsets[:, None] * HIDDEN_SIZE + column_offsets[None, :]
        valid_rows = tl.minimum(BLOCK_ROWS, row_count - first_row)
        tle.dsa.copy(
            input_ptr + offsets, input_buffer, [valid_rows, HIDDEN_SIZE]
        )
        tle.dsa.copy(
            residual_ptr + offsets, residual_buffer, [valid_rows, HIDDEN_SIZE]
        )
        mask = (row_offsets[:, None] < row_count) & (
            column_offsets[None, :] < HIDDEN_SIZE
        )
        input_values = tl.where(mask, tle.dsa.to_tensor(input_buffer), 0).to(
            tl.float32
        )
        residual_values = tl.where(
            mask, tle.dsa.to_tensor(residual_buffer), 0
        ).to(tl.float32)
        residual_sum = input_values + residual_values
        inverse_rms = tl.rsqrt(
            tl.sum(residual_sum * residual_sum, 1) / HIDDEN_SIZE + EPS
        )
        tl.store(residual_ptr + offsets, residual_sum, mask)
        tl.store(
            input_ptr + offsets,
            (residual_sum * inverse_rms[:, None]) * weight[None, :],
            mask,
        )


@triton.jit
def _rmsnorm_tle_dsa_compact(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_count,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    PROGRAM_COUNT: tl.constexpr,
):
    column_offsets = tl.arange(0, BLOCK_COLS)
    tile_row_offsets = tl.arange(0, BLOCK_ROWS)
    weight_buffer = tle.dsa.alloc(
        [BLOCK_COLS], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    tle.dsa.copy(weight_ptr + column_offsets, weight_buffer, [HIDDEN_SIZE])
    weight = tle.dsa.to_tensor(weight_buffer)
    for first_row in tl.range(
        tl.program_id(0) * BLOCK_ROWS, row_count, PROGRAM_COUNT * BLOCK_ROWS
    ):
        row_offsets = first_row + tile_row_offsets
        offsets = row_offsets[:, None] * HIDDEN_SIZE + column_offsets[None, :]
        mask = (row_offsets[:, None] < row_count) & (
            column_offsets[None, :] < HIDDEN_SIZE
        )
        input_values = tl.load(input_ptr + offsets, mask, other=0).to(
            tl.float32
        )
        residual_values = tl.load(residual_ptr + offsets, mask, other=0).to(
            tl.float32
        )
        residual_sum = input_values + residual_values
        inverse_rms = tl.rsqrt(
            tl.sum(residual_sum * residual_sum, 1) / HIDDEN_SIZE + EPS
        )
        tl.store(residual_ptr + offsets, residual_sum, mask)
        tl.store(
            input_ptr + offsets,
            (residual_sum * inverse_rms[:, None]) * weight[None, :],
            mask,
        )


@triton.jit
def _rmsnorm_tle_dsa_split(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_count,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HEAD_COLS: tl.constexpr,
    TAIL_COLS: tl.constexpr,
    PROGRAM_COUNT: tl.constexpr,
):
    head_columns = tl.arange(0, HEAD_COLS)
    tail_columns = HEAD_COLS + tl.arange(0, TAIL_COLS)
    tile_row_offsets = tl.arange(0, BLOCK_ROWS)
    head_weight_buffer = tle.dsa.alloc(
        [HEAD_COLS], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    tail_weight_buffer = tle.dsa.alloc(
        [TAIL_COLS], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    tle.dsa.copy(weight_ptr + head_columns, head_weight_buffer, [HEAD_COLS])
    tle.dsa.copy(
        weight_ptr + tail_columns,
        tail_weight_buffer,
        [HIDDEN_SIZE - HEAD_COLS],
    )
    head_weight = tle.dsa.to_tensor(head_weight_buffer)
    tail_weight = tle.dsa.to_tensor(tail_weight_buffer)
    for first_row in tl.range(
        tl.program_id(0) * BLOCK_ROWS, row_count, PROGRAM_COUNT * BLOCK_ROWS
    ):
        row_offsets = first_row + tile_row_offsets
        head_offsets = (
            row_offsets[:, None] * HIDDEN_SIZE + head_columns[None, :]
        )
        tail_offsets = (
            row_offsets[:, None] * HIDDEN_SIZE + tail_columns[None, :]
        )
        row_mask = row_offsets[:, None] < row_count
        tail_mask = row_mask & (tail_columns[None, :] < HIDDEN_SIZE)
        head_input = tl.load(input_ptr + head_offsets, row_mask, other=0).to(
            tl.float32
        )
        head_residual = tl.load(
            residual_ptr + head_offsets, row_mask, other=0
        ).to(tl.float32)
        head_sum = head_input + head_residual
        tail_input = tl.load(input_ptr + tail_offsets, tail_mask, other=0).to(
            tl.float32
        )
        tail_residual = tl.load(
            residual_ptr + tail_offsets, tail_mask, other=0
        ).to(tl.float32)
        tail_sum = tail_input + tail_residual
        inverse_rms = tl.rsqrt(
            (tl.sum(head_sum * head_sum, 1) + tl.sum(tail_sum * tail_sum, 1))
            / HIDDEN_SIZE
            + EPS
        )
        tl.store(residual_ptr + head_offsets, head_sum, row_mask)
        tl.store(residual_ptr + tail_offsets, tail_sum, tail_mask)
        tl.store(
            input_ptr + head_offsets,
            (head_sum * inverse_rms[:, None]) * head_weight[None, :],
            row_mask,
        )
        tl.store(
            input_ptr + tail_offsets,
            (tail_sum * inverse_rms[:, None]) * tail_weight[None, :],
            tail_mask,
        )


@triton.jit
def _rmsnorm_tle_dsa_three_segments(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_count,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    PROGRAM_COUNT: tl.constexpr,
):
    first_columns = tl.arange(0, 2048)
    second_columns = first_columns + 2048
    third_columns = first_columns + 4096
    first_weight_buffer = tle.dsa.alloc(
        [2048], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    second_weight_buffer = tle.dsa.alloc(
        [2048], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    third_weight_buffer = tle.dsa.alloc(
        [2048], weight_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    tle.dsa.copy(weight_ptr + first_columns, first_weight_buffer, [2048])
    tle.dsa.copy(weight_ptr + second_columns, second_weight_buffer, [2048])
    tle.dsa.copy(
        weight_ptr + third_columns, third_weight_buffer, [HIDDEN_SIZE - 4096]
    )
    first_weight = tle.dsa.to_tensor(first_weight_buffer)
    second_weight = tle.dsa.to_tensor(second_weight_buffer)
    third_weight = tle.dsa.to_tensor(third_weight_buffer)
    tile_row_offsets = tl.arange(0, BLOCK_ROWS)
    for first_row in tl.range(
        tl.program_id(0) * BLOCK_ROWS, row_count, PROGRAM_COUNT * BLOCK_ROWS
    ):
        row_offsets = first_row + tile_row_offsets
        row_mask = row_offsets[:, None] < row_count
        third_mask = row_mask & (third_columns[None, :] < HIDDEN_SIZE)
        first_offsets = (
            row_offsets[:, None] * HIDDEN_SIZE + first_columns[None, :]
        )
        second_offsets = (
            row_offsets[:, None] * HIDDEN_SIZE + second_columns[None, :]
        )
        third_offsets = (
            row_offsets[:, None] * HIDDEN_SIZE + third_columns[None, :]
        )
        first_sum = tl.load(input_ptr + first_offsets, row_mask, 0).to(
            tl.float32
        ) + tl.load(residual_ptr + first_offsets, row_mask, 0).to(tl.float32)
        second_sum = tl.load(input_ptr + second_offsets, row_mask, 0).to(
            tl.float32
        ) + tl.load(residual_ptr + second_offsets, row_mask, 0).to(tl.float32)
        third_sum = tl.load(input_ptr + third_offsets, third_mask, 0).to(
            tl.float32
        ) + tl.load(residual_ptr + third_offsets, third_mask, 0).to(tl.float32)
        sum_of_squares = (
            tl.sum(first_sum * first_sum, 1)
            + tl.sum(second_sum * second_sum, 1)
            + tl.sum(third_sum * third_sum, 1)
        )
        inverse_rms = tl.rsqrt(sum_of_squares / HIDDEN_SIZE + EPS)
        tl.store(residual_ptr + first_offsets, first_sum, row_mask)
        tl.store(residual_ptr + second_offsets, second_sum, row_mask)
        tl.store(residual_ptr + third_offsets, third_sum, third_mask)
        tl.store(
            input_ptr + first_offsets,
            (first_sum * inverse_rms[:, None]) * first_weight[None, :],
            row_mask,
        )
        tl.store(
            input_ptr + second_offsets,
            (second_sum * inverse_rms[:, None]) * second_weight[None, :],
            row_mask,
        )
        tl.store(
            input_ptr + third_offsets,
            (third_sum * inverse_rms[:, None]) * third_weight[None, :],
            third_mask,
        )


def _launch_tle(
    input_tensor, residual, weight, eps, row_count, hidden_size, version
):
    if 4096 < hidden_size <= 6144:
        is_v2 = version == "v2"
        rows_per_program = (
            1 if row_count < 128 or weight.dtype == torch.float32 else 2
        )
        wide_tile_eligible = (
            row_count >= 64
            and input_tensor.dtype == weight.dtype
            and input_tensor.dtype in (torch.bfloat16, torch.float16)
        )
        if (
            wide_tile_eligible
            and hidden_size > 5120
            and hidden_size % 32 == 0
            and (128 <= row_count <= 256 or row_count >= 2048)
        ):
            program_count = min(triton.cdiv(row_count, 4), 40)
            v2_options = {"multibuffer": False} if is_v2 else {}
            _rmsnorm_tle_dsa_three_segments[(program_count,)](
                input_tensor,
                residual,
                weight,
                row_count,
                hidden_size,
                eps,
                BLOCK_ROWS=4,
                PROGRAM_COUNT=program_count,
                enable_fp_fusion=False,
                **v2_options,
            )
            return input_tensor, residual
        # A tail <= 512 cols leaves room for 4 rows_per_program in UB.
        four_rows = (
            wide_tile_eligible
            and row_count >= 1024
            and hidden_size <= 4608
            and hidden_size % 32 == 0
        )
        if four_rows:
            rows_per_program = 4
        elif wide_tile_eligible and row_count >= 64:
            rows_per_program = 2
        compile_options = (
            {"multibuffer": False}
            if is_v2 and wide_tile_eligible and hidden_size > 4608
            else {}
        )
        program_count = min(triton.cdiv(row_count, rows_per_program), 40)
        _rmsnorm_tle_dsa_split[(program_count,)](
            input_tensor,
            residual,
            weight,
            row_count,
            hidden_size,
            eps,
            BLOCK_ROWS=rows_per_program,
            HEAD_COLS=4096,
            TAIL_COLS=triton.next_power_of_2(hidden_size - 4096),
            PROGRAM_COUNT=program_count,
            enable_fp_fusion=False,
            enable_reduce_sum_strength=(
                is_v2
                and wide_tile_eligible
                and row_count >= 1024
                and hidden_size <= 5120
            ),
            **compile_options,
        )
        return input_tensor, residual
    if row_count >= 1024 or (
        row_count >= 256
        and hidden_size > 6144
        and weight.dtype != torch.float32
    ):
        if row_count < 1024:
            rows_per_program = 2 if hidden_size <= 7168 else 1
            compile_options = (
                {"multibuffer": False}
                if version == "v2" and hidden_size > 7168
                else {}
            )
        else:
            rows_per_program = (
                16
                if hidden_size <= 1024
                else (
                    8
                    if hidden_size <= 2048
                    else 4 if hidden_size <= 4096 else 2
                )
            )
            if hidden_size > 6144 and weight.dtype == torch.float32:
                rows_per_program = 1
            compile_options = {}
        program_count = min(triton.cdiv(row_count, rows_per_program), 40)
        _rmsnorm_tle_dsa_compact[(program_count,)](
            input_tensor,
            residual,
            weight,
            row_count,
            hidden_size,
            eps,
            BLOCK_ROWS=rows_per_program,
            BLOCK_COLS=triton.next_power_of_2(hidden_size),
            PROGRAM_COUNT=program_count,
            enable_fp_fusion=False,
            **compile_options,
        )
        return input_tensor, residual
    if row_count >= 32 and hidden_size <= 4096:
        rows_per_program = 4 if hidden_size <= 2048 and row_count >= 128 else 2
        program_count = min(triton.cdiv(row_count, rows_per_program), 40)
        _rmsnorm_tle_dsa_rows[(program_count,)](
            input_tensor,
            residual,
            weight,
            row_count,
            hidden_size,
            eps,
            BLOCK_ROWS=rows_per_program,
            BLOCK_COLS=triton.next_power_of_2(hidden_size),
            PROGRAM_COUNT=program_count,
            enable_fp_fusion=False,
        )
        return input_tensor, residual
    program_count = min(row_count, 40)
    _rmsnorm_tle_dsa[(program_count,)](
        input_tensor,
        residual,
        weight,
        row_count,
        hidden_size,
        eps,
        BLOCK_COLS=triton.next_power_of_2(hidden_size),
        PROGRAM_COUNT=program_count,
        enable_fp_fusion=False,
    )
    return input_tensor, residual


def triton_add_rmsnorm_(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    version = _get_version(x, residual, weight)
    row_count, hidden_size = x.shape
    if not row_count:
        return x, residual
    if row_count <= 2 and hidden_size <= 2048:
        if version == "v2" and hidden_size >= 1024:
            _rmsnorm_gpu_small[(row_count,)](
                x,
                residual,
                weight,
                hidden_size,
                eps,
                BLOCK_COLS=triton.next_power_of_2(hidden_size),
                enable_fp_fusion=False,
                enable_reduce_sum_strength=True,
            )
            return x, residual
        return triton_baseline(x, residual, weight, eps)
    if row_count <= 32 and 2048 < hidden_size <= 8192:
        compile_options = (
            {"multibuffer": False}
            if version == "v2" and row_count <= 2
            else {}
        )
        _rmsnorm_gpu_small[(row_count,)](
            x,
            residual,
            weight,
            hidden_size,
            eps,
            BLOCK_COLS=triton.next_power_of_2(hidden_size),
            enable_fp_fusion=False,
            enable_reduce_sum_strength=(
                version == "v2" and hidden_size > 6144
            ),
            **compile_options,
        )
        return x, residual
    if version != "v0":
        return _launch_tle(
            x, residual, weight, eps, row_count, hidden_size, version
        )
    block_columns = triton.next_power_of_2(hidden_size)
    if row_count >= 32:
        program_count = min(row_count, 40)
        _add_rmsnorm_persistent[(program_count,)](
            x,
            residual,
            weight,
            row_count,
            hidden_size,
            eps,
            BLOCK_COLS=block_columns,
            PROGRAM_COUNT=program_count,
            enable_fp_fusion=False,
        )
    else:
        _rmsnorm_gpu_small[(row_count,)](
            x,
            residual,
            weight,
            hidden_size,
            eps,
            BLOCK_COLS=block_columns,
            enable_fp_fusion=False,
        )
    return x, residual

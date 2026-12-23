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

"""Hygon implementation of in-place add + RMSNorm."""

import os
from importlib import import_module, metadata
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from packaging.version import InvalidVersion, Version

from flaggems_sglang.ops.triton_add_rmsnorm_ import (
    _add_rmsnorm_kernel,
    _validate_inputs,
)

__all__ = ["triton_add_rmsnorm_"]


def _get_version(
    input_tensor: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> str:
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v2")
    if version not in ("v0", "v1", "v2"):
        raise ValueError(f"Unknown GET_FLAGGEMS_VERSION: {version}")
    _validate_inputs(input_tensor, residual, weight)
    return version


MIN_HCU_TLE_RAW_VERSION = Version("0.7.1a1")
_RAW_PRIMITIVES = ("raw.call", "raw.call_smem")


def _has_hcu_tle_raw(*primitives: str) -> bool:
    """Require a supported FlagTree version and the actual HCU Raw backend.

    Call once during operator module initialization, before importing any
    Raw-only modules. If false, select the existing Triton/TLE implementation.
    The default requires both raw.call and raw.call_smem; callers may request
    only the primitive they need. Version alone is insufficient because wheels
    for different backends can share the same public version.
    """
    try:
        installed = Version(metadata.version("flagtree"))
    except (metadata.PackageNotFoundError, InvalidVersion):
        return False
    if Version(installed.public) < MIN_HCU_TLE_RAW_VERSION:
        return False

    required = primitives or _RAW_PRIMITIVES
    if not set(required).issubset(_RAW_PRIMITIVES):
        return False
    try:
        backend = import_module("triton._flagtree_backend")
        if backend.FLAGTREE_BACKEND != "hcu":
            return False
        tle = import_module("triton.experimental.tle")
        supported = set(tle.get_supported_primitives())
        if not set(required).issubset(supported):
            return False
        if not tle.is_tle_supported(required):
            return False
        language = import_module("triton.experimental.tle.language.raw")
        runtime = import_module("triton.experimental.tle.raw.hcu.runtime")
        return hasattr(runtime, "HCUJITFunction") and all(
            callable(getattr(language, name.split(".")[1], None))
            for name in required
        )
    except (ImportError, AttributeError):
        return False


_USE_HCU_RAW = _has_hcu_tle_raw("raw.call")
if _USE_HCU_RAW:
    import triton.experimental.tle.language.raw as raw
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="RmsWave",
    )
    def _wave_raw(*launch_args): ...

    @triton.jit
    def _rmsnorm_raw(
        input_ptr,
        residual_ptr,
        weight_ptr,
        row_count,
        HIDDEN_SIZE: tl.constexpr,
        EPS: tl.constexpr,
    ):
        raw.call(
            _wave_raw,
            [input_ptr, residual_ptr, weight_ptr, row_count, HIDDEN_SIZE, EPS],
        )


def _can_use_raw(input_tensor, weight, version):
    row_count, hidden_size = input_tensor.shape
    return (
        _USE_HCU_RAW
        and input_tensor.device.type == "cuda"
        and input_tensor.dtype == weight.dtype == torch.bfloat16
        and 512 <= hidden_size <= 1536
        and (128 if hidden_size <= 1024 else 512) <= row_count
        and (row_count <= 2048 or (hidden_size <= 1024 and version == "v2"))
        and hidden_size % 512 == 0
    )


def _launch_raw(input_tensor, residual, weight, eps, version):
    if (
        input_tensor.data_ptr() | residual.data_ptr() | weight.data_ptr()
    ) % 16:
        return _launch_v0(
            input_tensor, residual, weight, eps, *input_tensor.shape
        )
    row_count, hidden_size = input_tensor.shape
    waves_per_block = 2 if version == "v2" and row_count >= 1024 else 4
    _rmsnorm_raw[(triton.cdiv(row_count, waves_per_block),)](
        input_tensor,
        residual,
        weight,
        row_count,
        hidden_size,
        eps,
        num_warps=waves_per_block,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return input_tensor, residual


def _launch_v0(input_tensor, residual, weight, eps, row_count, hidden_size):
    block_columns = triton.next_power_of_2(hidden_size)
    if row_count <= 256:
        if row_count == 1 and hidden_size > 4096 and hidden_size % 2 != 0:
            _add_rmsnorm_rows[(row_count,)](
                input_tensor,
                residual,
                weight,
                row_count,
                hidden_size,
                eps,
                BLOCK_ROWS=1,
                BLOCK_COLS=block_columns,
                num_warps=8,
                enable_fp_fusion=False,
            )
        else:
            _add_rmsnorm_kernel[(row_count,)](
                input_tensor,
                residual,
                weight,
                hidden_size,
                eps,
                BLOCK_COLS=block_columns,
                num_warps=4 if block_columns <= 2048 else 8,
                enable_fp_fusion=False,
            )
        return input_tensor, residual
    # Reached only for row_count > 256: smaller batches return above.
    rows_per_program = 1
    if 1024 <= row_count < 2048 and 1024 < hidden_size <= 2048:
        rows_per_program = 2
    elif row_count == 2048 and hidden_size == 2048:
        rows_per_program = 2
    num_warps = 4 if hidden_size <= 2048 else 8
    if row_count <= 640 and hidden_size >= 5120:
        num_warps = 4
    elif row_count >= 2048 and hidden_size <= 2048:
        num_warps = 2
    if rows_per_program == 1:
        _add_rmsnorm_kernel[(row_count,)](
            input_tensor,
            residual,
            weight,
            hidden_size,
            eps,
            BLOCK_COLS=block_columns,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    else:
        _add_rmsnorm_rows[(triton.cdiv(row_count, rows_per_program),)](
            input_tensor,
            residual,
            weight,
            row_count,
            hidden_size,
            eps,
            BLOCK_ROWS=rows_per_program,
            BLOCK_COLS=block_columns,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return input_tensor, residual


@triton.jit
def _add_rmsnorm_rows(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_count,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    column_offsets = tl.arange(0, BLOCK_COLS)
    offsets = row_offsets[:, None] * HIDDEN_SIZE + column_offsets[None, :]
    mask = (row_offsets[:, None] < row_count) & (
        column_offsets[None, :] < HIDDEN_SIZE
    )
    input_values = tl.load(input_ptr + offsets, mask, other=0).to(tl.float32)
    residual = tl.load(residual_ptr + offsets, mask, other=0).to(tl.float32)
    residual_sum = input_values + residual
    mean_square = tl.sum(residual_sum * residual_sum, 1) / HIDDEN_SIZE
    inverse_rms = tl.rsqrt(mean_square + EPS)
    weight = tl.load(
        weight_ptr + column_offsets, column_offsets < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    output = (residual_sum * inverse_rms[:, None]) * weight[None, :]
    tl.store(residual_ptr + offsets, residual_sum, mask)
    tl.store(input_ptr + offsets, output, mask)


@triton.jit
def _gpu_row(
    input_ptr,
    residual_ptr,
    weight_ptr,
    row_index,
    column_offsets,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
):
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
    HALF_COLS: tl.constexpr = column_offsets.shape[0] // 2
    head_sum = tle.extract_tile(residual_sum, [0], [HALF_COLS])
    _, tail_sum = tl.split(tl.trans(tl.reshape(residual_sum, (2, HALF_COLS))))
    inverse_rms = tl.rsqrt(
        (tl.sum(head_sum * head_sum, 0) + tl.sum(tail_sum * tail_sum, 0))
        / HIDDEN_SIZE
        + EPS
    )
    weight = tl.load(
        weight_ptr + column_offsets, column_offsets < HIDDEN_SIZE, other=0
    ).to(tl.float32)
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
def _rmsnorm_tle_gpu(
    input_ptr,
    residual_ptr,
    weight_ptr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    _gpu_row(
        input_ptr,
        residual_ptr,
        weight_ptr,
        tl.program_id(0),
        tl.arange(0, BLOCK_COLS),
        HIDDEN_SIZE,
        EPS,
    )


@triton.jit
def _rmsnorm_split_columns(
    input_ptr,
    residual_ptr,
    weight_ptr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    HALF_COLS: tl.constexpr,
):
    row_index = tl.program_id(0)
    head_columns = tl.arange(0, HALF_COLS)
    tail_columns = head_columns + HALF_COLS
    head_offsets = row_index * HIDDEN_SIZE + head_columns
    tail_offsets = row_index * HIDDEN_SIZE + tail_columns
    head_input = tl.load(
        input_ptr + head_offsets, head_columns < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    head_residual = tl.load(
        residual_ptr + head_offsets, head_columns < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    head_sum = head_input + head_residual
    tail_input = tl.load(
        input_ptr + tail_offsets, tail_columns < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    tail_residual = tl.load(
        residual_ptr + tail_offsets, tail_columns < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    tail_sum = tail_input + tail_residual
    inverse_rms = tl.rsqrt(
        tl.sum(head_sum * head_sum + tail_sum * tail_sum, 0) / HIDDEN_SIZE
        + EPS
    )
    head_weight = tl.load(
        weight_ptr + head_columns, head_columns < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    tail_weight = tl.load(
        weight_ptr + tail_columns, tail_columns < HIDDEN_SIZE, other=0
    ).to(tl.float32)
    tl.store(residual_ptr + head_offsets, head_sum, head_columns < HIDDEN_SIZE)
    tl.store(residual_ptr + tail_offsets, tail_sum, tail_columns < HIDDEN_SIZE)
    tl.store(
        input_ptr + head_offsets,
        (head_sum * inverse_rms) * head_weight,
        head_columns < HIDDEN_SIZE,
    )
    tl.store(
        input_ptr + tail_offsets,
        (tail_sum * inverse_rms) * tail_weight,
        tail_columns < HIDDEN_SIZE,
    )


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
    if version != "v0":
        if _can_use_raw(x, weight, version):
            return _launch_raw(x, residual, weight, eps, version)
        if (
            2048 <= row_count <= 4096
            and 2048 < hidden_size <= 3072
            and hidden_size % 256 == 0
            and x.dtype == weight.dtype == torch.bfloat16
        ):
            _rmsnorm_split_columns[(row_count,)](
                x,
                residual,
                weight,
                hidden_size,
                eps,
                HALF_COLS=triton.next_power_of_2(hidden_size) // 2,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return x, residual
        if (
            row_count >= 2048
            and hidden_size > 2048
            and not 4096 < hidden_size <= 5120
        ):
            _rmsnorm_tle_gpu[(row_count,)](
                x,
                residual,
                weight,
                hidden_size,
                eps,
                BLOCK_COLS=triton.next_power_of_2(hidden_size),
                num_warps=4,
                enable_fp_fusion=False,
            )
            return x, residual
    return _launch_v0(x, residual, weight, eps, row_count, hidden_size)

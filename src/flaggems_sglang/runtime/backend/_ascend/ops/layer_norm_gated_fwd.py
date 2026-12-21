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

"""Ascend gated LayerNorm/RMSNorm with weighted RMS, general resident and streaming kernels.

GET_FLAGGEMS_VERSION selects the implementation once at import time:
The default v1 enables the TLE async pipeline. Set v0 to use Triton only.
Set the variable before importing FlagGems and restart to switch versions.
"""

import os
from math import isqrt

import torch
import triton
import triton.language as tl

_IMPLEMENTATION_VERSION = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _IMPLEMENTATION_VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_IMPLEMENTATION_VERSION!r}"
    )
if _IMPLEMENTATION_VERSION == "v1":
    try:
        import triton.experimental.tle.language as tle
    except ImportError as error:
        raise ImportError(
            "GET_FLAGGEMS_VERSION=v1 requires Triton TLE with Ascend DSA"
        ) from error
else:
    tle = None

_UNIFIED_BUFFER_BYTES = 192 * 1024


@triton.jit
def _load_tile(tensor_ptr, tile_mask, masked_value, USE_TLE: tl.constexpr):
    if USE_TLE:
        return tle.load(
            tensor_ptr, tile_mask, other=masked_value, is_async=True
        ).to(tl.float32)
    return tl.load(tensor_ptr, tile_mask, other=masked_value).to(tl.float32)


@triton.jit
def _apply_gate(normalized, gate, ACTIVATION: tl.constexpr, negative_one):
    IS_SILU: tl.constexpr = ACTIVATION == "silu"
    if IS_SILU:
        normalized = normalized * gate
    if IS_SILU or ACTIVATION == "sigmoid":
        # Runtime -1.0 avoids an extra vector add in Ascend SIMD negation.
        normalized = normalized * (1.0 / (1.0 + tl.exp(gate * negative_one)))
    return normalized


@triton.jit
def _load_input_chunk(
    input_ptr,
    residual_ptr,
    row_offset,
    columns,
    feature_mask,
    HAS_RESIDUAL: tl.constexpr,
):
    values = tl.load(
        input_ptr + row_offset + columns, feature_mask, other=0.0
    ).to(tl.float32)
    if HAS_RESIDUAL:
        values += tl.load(
            residual_ptr + row_offset + columns, feature_mask, other=0.0
        ).to(tl.float32)
    return values


@triton.jit
def _stream_row_kernel(
    input_ptr,
    gate_ptr,
    weight_ptr,
    bias_ptr,
    residual_ptr,
    output_ptr,
    residual_out_ptr,
    mean_ptr,
    rstd_ptr,
    eps,
    NUM_ROWS: tl.constexpr,
    NUM_FEATURES: tl.constexpr,
    CHUNK_FEATURES: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    SAVE_RESIDUAL: tl.constexpr,
    GATE_HEADS: tl.constexpr,
    GATE_TOKEN_STRIDE: tl.constexpr,
    GATE_HEAD_STRIDE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    negative_one,
):
    """Two-pass streaming kernel for rows wider than UB capacity."""
    chunk_offsets = tl.arange(0, CHUNK_FEATURES)
    program_id = tl.program_id(0)
    num_chunks: tl.constexpr = tl.cdiv(NUM_FEATURES, CHUNK_FEATURES)

    for assigned_row in range(program_id, NUM_ROWS, NUM_PROGRAMS):
        row_index = (
            assigned_row.to(tl.int64)
            if NUM_ROWS * NUM_FEATURES >= 2**31 or GATE_HEADS
            else assigned_row
        )
        row_offset = row_index * NUM_FEATURES
        gate_row_offset = (
            (row_index // GATE_HEADS) * GATE_TOKEN_STRIDE
            + (row_index % GATE_HEADS) * GATE_HEAD_STRIDE
            if GATE_HEADS
            else row_offset
        )

        # Pass 1: accumulate row statistics (and save residual sum) before any
        # in-place write to the output.
        mean = 0.0
        sum_squares = 0.0
        feature_count = 0.0
        squares_by_lane = tl.full((CHUNK_FEATURES,), 0.0, tl.float32)

        for chunk_index in tl.range(0, num_chunks, 1, num_stages=NUM_STAGES):
            columns = chunk_index * CHUNK_FEATURES + chunk_offsets
            feature_mask = columns < NUM_FEATURES
            chunk = _load_input_chunk(
                input_ptr,
                residual_ptr,
                row_offset,
                columns,
                feature_mask,
                HAS_RESIDUAL,
            )
            if SAVE_RESIDUAL:
                tl.store(
                    residual_out_ptr + row_offset + columns,
                    chunk,
                    feature_mask,
                )
            if IS_RMS_NORM:
                squares_by_lane += chunk * chunk
            else:
                chunk_count = tl.minimum(
                    CHUNK_FEATURES, NUM_FEATURES - chunk_index * CHUNK_FEATURES
                ).to(tl.float32)
                chunk_mean = tl.sum(chunk, 0) / chunk_count
                centered = tl.where(feature_mask, chunk - chunk_mean, 0.0)
                chunk_sum_squares = tl.sum(centered * centered, 0)
                if chunk_index == 0:
                    # Avoid squaring a large finite mean only to multiply it by zero.
                    mean = chunk_mean
                    sum_squares = chunk_sum_squares
                    feature_count = chunk_count
                else:
                    combined_count = feature_count + chunk_count
                    mean_delta = chunk_mean - mean
                    mean += mean_delta * (chunk_count / combined_count)
                    sum_squares += (
                        chunk_sum_squares
                        + mean_delta
                        * mean_delta
                        * (feature_count * chunk_count / combined_count)
                    )
                    feature_count = combined_count

        if IS_RMS_NORM:
            sum_squares = tl.sum(squares_by_lane, 0)
        else:
            tl.store(mean_ptr + row_index, mean)
        rstd = 1.0 / tl.sqrt(sum_squares / NUM_FEATURES + eps)
        tl.store(rstd_ptr + row_index, rstd)

        # Pass 2: normalize, apply affine transform and gate, store output.
        for chunk_index in tl.range(0, num_chunks, 1, num_stages=NUM_STAGES):
            columns = chunk_index * CHUNK_FEATURES + chunk_offsets
            feature_mask = columns < NUM_FEATURES
            values = _load_input_chunk(
                input_ptr,
                residual_ptr,
                row_offset,
                columns,
                feature_mask,
                HAS_RESIDUAL,
            )
            normalized = (
                values * rstd if IS_RMS_NORM else (values - mean) * rstd
            )
            if HAS_WEIGHT:
                normalized *= tl.load(weight_ptr + columns, feature_mask).to(
                    tl.float32
                )
            if HAS_BIAS:
                normalized += tl.load(bias_ptr + columns, feature_mask).to(
                    tl.float32
                )
            gate = tl.load(
                gate_ptr + gate_row_offset + columns, feature_mask, other=0.0
            ).to(tl.float32)
            normalized = _apply_gate(
                normalized, gate, ACTIVATION, negative_one
            )
            tl.store(
                output_ptr + row_offset + columns, normalized, feature_mask
            )


@triton.jit
def _fast_rms_kernel(
    input_ptr,
    gate_ptr,
    weight_ptr,
    output_ptr,
    rstd_ptr,
    residual_out_ptr,
    NUM_ROWS: tl.constexpr,
    NUM_FEATURES: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    ACTIVATION: tl.constexpr,
    BALANCE_ROWS: tl.constexpr,
    USE_TLE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    negative_one,
):
    """Dense weighted RMSNorm. Keep the weight across tiles owned by one core."""
    program_id = tl.program_id(0)
    columns = tl.arange(0, BLOCK_FEATURES)
    if USE_TLE or BALANCE_ROWS:
        weight = tl.load(
            weight_ptr + columns, columns < NUM_FEATURES, other=0.0
        ).to(tl.float32)
    if NUM_ROWS * NUM_FEATURES >= 2**31:
        program_id = program_id.to(tl.int64)
    if BALANCE_ROWS:
        rows_per_program = NUM_ROWS // NUM_PROGRAMS
        extra_rows = NUM_ROWS % NUM_PROGRAMS
        first_row = program_id * rows_per_program + tl.minimum(
            program_id, extra_rows
        )
        row_end = (
            first_row
            + rows_per_program
            + (program_id < extra_rows).to(tl.int32)
        )
        first_tile, tile_end, tile_step = (
            0,
            tl.cdiv(tl.cdiv(NUM_ROWS, NUM_PROGRAMS), BLOCK_ROWS),
            1,
        )
    elif tl.cdiv(NUM_ROWS, BLOCK_ROWS) <= NUM_PROGRAMS:
        first_row, row_end = program_id * BLOCK_ROWS, NUM_ROWS
        first_tile, tile_end, tile_step = 0, 1, 1
    else:
        first_row, row_end = 0, NUM_ROWS
        first_tile, tile_end, tile_step = (
            program_id,
            tl.cdiv(NUM_ROWS, BLOCK_ROWS),
            NUM_PROGRAMS,
        )

    for tile_id in tl.range(
        first_tile, tile_end, tile_step, num_stages=NUM_STAGES
    ):
        tile_index = tile_id.to(tl.int64) if NUM_ROWS >= 2**31 else tile_id
        rows = first_row + tile_index * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        offsets = rows[:, None] * NUM_FEATURES + columns[None, :]
        row_mask = (
            rows < row_end if BALANCE_ROWS or NUM_ROWS % BLOCK_ROWS else True
        )
        tile_mask = (rows[:, None] < row_end) & (
            columns[None, :] < NUM_FEATURES
        )
        if (
            not BALANCE_ROWS
            and NUM_ROWS % BLOCK_ROWS == 0
            and BLOCK_FEATURES == NUM_FEATURES
        ):
            tile_mask = True
        masked_value: tl.constexpr = (
            None if BLOCK_FEATURES == NUM_FEATURES and not USE_TLE else 0.0
        )
        values = _load_tile(
            input_ptr + offsets, tile_mask, masked_value, USE_TLE
        )
        if residual_out_ptr is not None:
            tl.store(residual_out_ptr + offsets, values, tile_mask)
        sum_of_squares = tl.sum(values * values, 1)
        if USE_TLE or (
            not BALANCE_ROWS and tl.cdiv(NUM_ROWS, BLOCK_ROWS) <= NUM_PROGRAMS
        ):
            rstd = tl.rsqrt(sum_of_squares * (1.0 / NUM_FEATURES) + EPSILON)
        else:
            rstd = 1.0 / tl.sqrt(sum_of_squares / NUM_FEATURES + EPSILON)
        tl.store(rstd_ptr + rows, rstd, row_mask)
        if BALANCE_ROWS:
            gate = _load_tile(
                gate_ptr + offsets, tile_mask, masked_value, USE_TLE
            )
        normalized = values * rstd[:, None]
        if not (BALANCE_ROWS or USE_TLE):
            weight = tl.load(
                weight_ptr + columns, columns < NUM_FEATURES, other=0.0
            ).to(tl.float32)
        normalized *= weight[None, :]
        if not BALANCE_ROWS:
            gate = _load_tile(gate_ptr + offsets, tile_mask, 0.0, USE_TLE)
        gated_output = _apply_gate(normalized, gate, ACTIVATION, negative_one)
        tl.store(output_ptr + offsets, gated_output, tile_mask)


@triton.jit
def _row_tile_kernel(
    input_ptr,
    gate_ptr,
    weight_ptr,
    bias_ptr,
    residual_ptr,
    output_ptr,
    residual_out_ptr,
    mean_ptr,
    rstd_ptr,
    NUM_ROWS: tl.constexpr,
    NUM_FEATURES: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    SAVE_RESIDUAL: tl.constexpr,
    GATE_HEADS: tl.constexpr,
    GATE_TOKEN_STRIDE: tl.constexpr,
    GATE_HEAD_STRIDE: tl.constexpr,
    negative_one,
):
    """Normalize a full row in UB, including optional residual and affine terms."""
    program_id = tl.program_id(0)
    columns = tl.arange(0, BLOCK_FEATURES)
    if NUM_ROWS * NUM_FEATURES >= 2**31 or GATE_HEADS:
        program_id = program_id.to(tl.int64)
    for wave in range(tl.cdiv(NUM_ROWS, BLOCK_ROWS * NUM_PROGRAMS)):
        wave_index = wave.to(tl.int64) if NUM_ROWS >= 2**31 else wave
        rows = (
            program_id + wave_index * NUM_PROGRAMS
        ) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        offsets = rows[:, None] * NUM_FEATURES + columns[None, :]
        tile_mask = (rows[:, None] < NUM_ROWS) & (
            columns[None, :] < NUM_FEATURES
        )
        if (
            NUM_ROWS % (BLOCK_ROWS * NUM_PROGRAMS) == 0
            and BLOCK_FEATURES == NUM_FEATURES
        ):
            tile_mask = True
        values = tl.load(input_ptr + offsets, tile_mask, other=0.0).to(
            tl.float32
        )
        if HAS_RESIDUAL:
            values += tl.load(residual_ptr + offsets, tile_mask, other=0.0).to(
                tl.float32
            )
        if SAVE_RESIDUAL:
            tl.store(residual_out_ptr + offsets, values, tile_mask)

        if not IS_RMS_NORM:
            mean = tl.sum(values, 1) / NUM_FEATURES
            tl.store(mean_ptr + rows, mean, rows < NUM_ROWS)
            values = tl.where(
                columns[None, :] < NUM_FEATURES, values - mean[:, None], 0.0
            )
        rstd = 1.0 / tl.sqrt(
            tl.sum(values * values, 1) / NUM_FEATURES + EPSILON
        )
        tl.store(rstd_ptr + rows, rstd, rows < NUM_ROWS)
        normalized = values * rstd[:, None]
        if HAS_WEIGHT:
            weight = tl.load(
                weight_ptr + columns, columns < NUM_FEATURES, other=0.0
            )
            normalized *= weight.to(tl.float32)[None, :]
        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + columns, columns < NUM_FEATURES, other=0.0
            )
            normalized += bias.to(tl.float32)[None, :]
        gate_offsets = offsets
        if GATE_HEADS:
            gate_row_offsets = (rows // GATE_HEADS) * GATE_TOKEN_STRIDE + (
                rows % GATE_HEADS
            ) * GATE_HEAD_STRIDE
            gate_offsets = gate_row_offsets[:, None] + columns[None, :]
        gate = tl.load(gate_ptr + gate_offsets, tile_mask, other=0.0).to(
            tl.float32
        )
        gated_output = _apply_gate(normalized, gate, ACTIVATION, negative_one)
        tl.store(output_ptr + offsets, gated_output, tile_mask)


def _resident_tile_rows(num_rows, block_features, weighted_rms, num_cores):
    # Align each FP32 vector to a DMA block. Weighted RMS holds three vectors
    # in UB, while the fused residual/centering/affine path can hold six.
    vector_bytes = triton.cdiv(block_features * 4, 32) * 32
    bytes_per_row = vector_bytes * (3 if weighted_rms else 6)
    max_resident_rows = max(1, _UNIFIED_BUFFER_BYTES // bytes_per_row)
    rows_per_core = triton.cdiv(num_rows, num_cores)

    target_rows = isqrt(
        num_rows * max_resident_rows // triton.next_power_of_2(num_cores)
    )
    transfer_rows = max(
        8, max_resident_rows // 4, min(32, max_resident_rows // 2)
    )
    target_rows = min(
        num_rows, max(rows_per_core, min(transfer_rows, max(8, target_rows)))
    )
    # Round up the target, while keeping the tile within UB capacity.
    max_block_rows = 1 << (max_resident_rows.bit_length() - 1)
    block_rows = min(max_block_rows, triton.next_power_of_2(target_rows))
    return block_rows, max_resident_rows, rows_per_core


def _launch_weighted_rms(
    x,
    gate,
    weight,
    output,
    rstd,
    residual_out,
    activation,
    eps,
    block_features,
    num_cores,
):
    num_rows, num_features = x.shape
    block_rows, max_resident_rows, rows_per_core = _resident_tile_rows(
        num_rows, block_features, weighted_rms=True, num_cores=num_cores
    )
    num_programs = min(triton.cdiv(num_rows, block_rows), num_cores)
    tiles_per_core = triton.cdiv(rows_per_core, block_rows)
    # Redistribute narrow tiles if the last wave leaves too many rows idle.
    balance_rows = (
        2 * rows_per_core >= max_resident_rows
        and block_rows >= 16
        and (
            4 * rows_per_core <= 3 * tiles_per_core * block_rows
            or (tiles_per_core == 2 and rows_per_core % block_rows != 0)
        )
    )
    if balance_rows:
        block_rows = triton.cdiv(rows_per_core, tiles_per_core)
        num_programs = min(num_rows, num_cores)
    use_tle = (
        _IMPLEMENTATION_VERSION == "v1"
        and not balance_rows
        and num_features == triton.next_power_of_2(max(1, num_features))
        and num_rows % block_rows == 0
        and num_rows * num_features < 2**31
        and triton.cdiv(num_rows, block_rows) > num_cores
    )
    # Keep the full contiguous transfer if eight half-precision rows fill UB.
    single_buffer = x.dtype != torch.float32 and max_resident_rows // 8 == 1
    num_stages = 2 if use_tle and block_rows >= 2 and not single_buffer else 1
    _fast_rms_kernel[(num_programs,)](
        x,
        gate,
        weight,
        output,
        rstd,
        residual_out,
        NUM_ROWS=num_rows,
        NUM_FEATURES=num_features,
        EPSILON=eps,
        BLOCK_ROWS=block_rows // num_stages,
        BLOCK_FEATURES=block_features,
        NUM_PROGRAMS=num_programs,
        ACTIVATION=activation,
        BALANCE_ROWS=balance_rows,
        USE_TLE=use_tle,
        NUM_STAGES=num_stages,
        negative_one=-1.0,
        num_warps=4,
        num_stages=num_stages,
        multibuffer=num_stages > 1,
    )


def layer_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
    g_strided: tuple[int, int, int] | None = None,
):
    num_rows, num_features = x.shape
    if g_strided is None and g.shape != x.shape:
        raise ValueError("g.shape must match x.shape")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if g_strided is None and not g.is_contiguous():
        raise ValueError("g must be contiguous")
    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is not None:
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            assert tensor.shape == (num_features,)
    if residual is not None:
        if not residual.is_contiguous():
            raise ValueError("residual must be contiguous")
        assert residual.shape == x.shape
        residual_dtype = residual.dtype
    if num_features > 65536 // x.element_size():
        raise RuntimeError(
            "This layer norm doesn't support feature dim >= 64KB."
        )

    output = x if out_dtype is None else torch.empty_like(x, dtype=out_dtype)
    save_residual = residual is not None or residual_dtype not in (
        None,
        x.dtype,
    )
    residual_out = (
        torch.empty_like(x, dtype=residual_dtype) if save_residual else None
    )
    rstd = torch.empty((num_rows,), device=x.device, dtype=torch.float32)
    mean = None if is_rms_norm else torch.empty_like(rstd)
    outputs = (output, mean, rstd, residual_out if save_residual else x)
    if num_rows == 0:
        return outputs

    activation = "silu" if activation == "swish" else activation
    num_cores = triton.runtime.driver.active.utils.get_device_properties(
        x.device.index
    )["num_vectorcore"]
    gate_heads, gate_token_stride, gate_head_stride = g_strided or (0, 0, 0)
    # Same-dtype affine/output and FP32 or input-dtype residuals use the
    # single-row UB budget with 12 KiB reserved for reduction scratch.
    standard_dtypes = (
        output.dtype == x.dtype
        and (weight is None or weight.dtype == x.dtype)
        and (bias is None or bias.dtype == x.dtype)
        and residual_dtype in (None, x.dtype, torch.float32)
    )
    max_resident_features = (
        (_UNIFIED_BUFFER_BYTES - 12 * 1024) // 10
        if standard_dtypes
        else _UNIFIED_BUFFER_BYTES // 24
    )
    if num_features > max_resident_features:
        if standard_dtypes and is_rms_norm:
            chunk_features, num_stages = 4096, 2
        else:
            chunk_features, num_stages = (8192 if standard_dtypes else 1024), 1
        num_programs = min(num_rows, num_cores)
        _stream_row_kernel[(num_programs,)](
            x,
            g,
            weight,
            bias,
            residual,
            output,
            residual_out,
            mean,
            rstd,
            eps,
            NUM_ROWS=num_rows,
            NUM_FEATURES=num_features,
            CHUNK_FEATURES=chunk_features,
            NUM_PROGRAMS=num_programs,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_RESIDUAL=residual is not None,
            SAVE_RESIDUAL=save_residual,
            GATE_HEADS=gate_heads,
            GATE_TOKEN_STRIDE=gate_token_stride,
            GATE_HEAD_STRIDE=gate_head_stride,
            NUM_STAGES=num_stages,
            negative_one=-1.0,
            num_warps=4,
            num_stages=num_stages,
            multibuffer=num_stages > 1,
        )
        return outputs

    padded_features = triton.next_power_of_2(max(1, num_features))
    avoid_padding = (
        num_features > _UNIFIED_BUFFER_BYTES // 24
        or 2 * (padded_features - num_features) >= num_features
    )
    block_features = (
        num_features if num_features and avoid_padding else padded_features
    )
    weighted_rms = (
        is_rms_norm
        and standard_dtypes
        and weight is not None
        and weight.dtype == g.dtype == x.dtype
        and bias is None
        and residual is None
        and g_strided is None
        # This kernel can hoist weight loads across in-place output stores.
        and (out_dtype is not None or not torch._C._overlaps(x, weight))
    )
    if weighted_rms and block_features * 12 <= _UNIFIED_BUFFER_BYTES:
        _launch_weighted_rms(
            x,
            g,
            weight,
            output,
            rstd,
            residual_out,
            activation,
            eps,
            block_features,
            num_cores,
        )
    else:
        block_rows, _, _ = _resident_tile_rows(
            num_rows, block_features, weighted_rms, num_cores
        )
        num_programs = min(triton.cdiv(num_rows, block_rows), num_cores)
        _row_tile_kernel[(num_programs,)](
            x,
            g,
            weight,
            bias,
            residual,
            output,
            residual_out,
            mean,
            rstd,
            NUM_ROWS=num_rows,
            NUM_FEATURES=num_features,
            EPSILON=eps,
            BLOCK_ROWS=block_rows,
            BLOCK_FEATURES=block_features,
            NUM_PROGRAMS=num_programs,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_RESIDUAL=residual is not None,
            SAVE_RESIDUAL=save_residual,
            GATE_HEADS=gate_heads,
            GATE_TOKEN_STRIDE=gate_token_stride,
            GATE_HEAD_STRIDE=gate_head_stride,
            negative_one=-1.0,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    return outputs


__all__ = ["layer_norm_gated_fwd"]

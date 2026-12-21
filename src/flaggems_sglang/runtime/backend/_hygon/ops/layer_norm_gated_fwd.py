# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Hygon DCU optimized Triton implementation for layer_norm_gated_fwd.

Set GET_FLAGGEMS_VERSION before importing FlagGems. The default v1 enables
TLE explicit wave layouts on gfx936. Set v0 to use standard Triton layouts.
"""

import os

import torch
import triton
import triton.language as tl

_selected_version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _selected_version not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_selected_version!r}"
    )

tle = None
if _selected_version == "v1":
    try:
        from triton.experimental.tle import language as tle
    except ImportError as error:
        raise ImportError(
            "GET_FLAGGEMS_VERSION=v1 requires Triton TLE explicit-layout "
            "support; use GET_FLAGGEMS_VERSION=v0 without TLE."
        ) from error
    if not all(
        hasattr(getattr(tle, "gpu", None), name)
        for name in ("set_layout", "BlockEncoding", "SlicedEncoding")
    ):
        raise ImportError(
            "GET_FLAGGEMS_VERSION=v1 requires Triton TLE explicit-layout support."
        )

_GATE_ACTIVATIONS = {"sigmoid": "sigmoid", "swish": "silu", "silu": "silu"}
_WAVE_SIZE = 64
_VECTOR_BYTES = 16
_WAVE_BYTES = _WAVE_SIZE * _VECTOR_BYTES
_SINGLE_PASS_MAX_WIDTH = 4096
_MIN_FP32_RSQRT_EPS = 1e-30


def _supports_tle_layout(device):
    if not triton.__version__.startswith("3.6."):
        return False
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":")[0] == "gfx936"


@triton.jit
def _apply_gate(
    affine_values,
    gate_values,
    GATE_ACTIVATION: tl.constexpr,
    IS_QUARTER_SCALED: tl.constexpr,
):
    """Scale the sigmoid denominator by 1/4 to avoid flushing small reciprocals."""
    quarter_denominator = tl.fma(0.25, tl.exp(-gate_values), 0.25)
    four_times_sigmoid = tl.inline_asm_elementwise(
        asm="v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[quarter_denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    if not IS_QUARTER_SCALED:
        affine_values = affine_values * 0.25
    return (
        (affine_values * gate_values) * four_times_sigmoid
        if GATE_ACTIVATION == "silu"
        else affine_values * four_times_sigmoid
    )


@triton.jit
def _rms_gated_1d_fast_kernel(
    input_ptr,
    gate_ptr,
    weight_ptr,
    output_ptr,
    rstd_ptr,
    eps,
    GATE_ACTIVATION: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    LOAD_WEIGHT_BEFORE_NORM: tl.constexpr,
):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_COLS)
    offsets = row * BLOCK_COLS + col_offsets
    input_values = tl.load(input_ptr + offsets).to(tl.float32)
    if LOAD_WEIGHT_BEFORE_NORM:
        weight_values = tl.load(weight_ptr + col_offsets).to(tl.float32)
    rstd = tl.rsqrt(
        tl.sum(input_values * input_values, axis=0) * (1.0 / BLOCK_COLS) + eps
    )
    tl.store(rstd_ptr + row, rstd)
    if not LOAD_WEIGHT_BEFORE_NORM:
        weight_values = tl.load(weight_ptr + col_offsets).to(tl.float32)
    affine_values = input_values * (rstd * 0.25) * weight_values
    gate_values = tl.load(gate_ptr + offsets).to(tl.float32)
    tl.store(
        output_ptr + offsets,
        _apply_gate(affine_values, gate_values, GATE_ACTIVATION, True),
    )


@triton.jit
def _rms_gated_2d_fast_kernel(
    input_ptr,
    gate_ptr,
    weight_ptr,
    output_ptr,
    rstd_ptr,
    num_rows,
    eps,
    GATE_ACTIVATION: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    USE_TLE: tl.constexpr,
    COLS_PER_THREAD: tl.constexpr,
    LANES_PER_WAVE_ROWS: tl.constexpr,
    LANES_PER_WAVE_COLS: tl.constexpr,
    WAVES_PER_BLOCK_ROWS: tl.constexpr,
    FULL_ROW_TILES: tl.constexpr,
    LOAD_WEIGHT_BEFORE_NORM: tl.constexpr,
    GATE_LOAD_STAGE: tl.constexpr,
):
    row_tile = tl.program_id(0)
    row_offsets = row_tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_offsets = tl.arange(0, BLOCK_COLS)
    if USE_TLE:
        layout: tl.constexpr = tle.gpu.BlockEncoding(
            (1, COLS_PER_THREAD),
            (LANES_PER_WAVE_ROWS, LANES_PER_WAVE_COLS),
            (WAVES_PER_BLOCK_ROWS, 1),
            (1, 0),
        )
        row_offsets = tle.gpu.set_layout(
            row_offsets, tle.gpu.SlicedEncoding(1, layout)
        )
        col_offsets = tle.gpu.set_layout(
            col_offsets, tle.gpu.SlicedEncoding(0, layout)
        )
    offsets = row_offsets[:, None] * BLOCK_COLS + col_offsets[None, :]
    row_mask = None if FULL_ROW_TILES else (row_offsets < num_rows)
    mask = None if FULL_ROW_TILES else row_mask[:, None]
    padding_value = None if FULL_ROW_TILES else 0.0
    input_values = tl.load(
        input_ptr + offsets, mask=mask, other=padding_value
    ).to(tl.float32)
    if LOAD_WEIGHT_BEFORE_NORM:
        weight_values = tl.load(weight_ptr + col_offsets).to(tl.float32)
    if GATE_LOAD_STAGE == "before_reduction":
        gate_values = tl.load(
            gate_ptr + offsets, mask=mask, other=padding_value
        ).to(tl.float32)
    rstd = tl.rsqrt(
        tl.sum(input_values * input_values, axis=1) * (1.0 / BLOCK_COLS) + eps
    )
    if GATE_LOAD_STAGE == "before_rstd_store":
        gate_values = tl.load(
            gate_ptr + offsets, mask=mask, other=padding_value
        ).to(tl.float32)
    tl.store(rstd_ptr + row_offsets, rstd, mask=row_mask)
    if not LOAD_WEIGHT_BEFORE_NORM:
        weight_values = tl.load(weight_ptr + col_offsets).to(tl.float32)
    affine_values = (
        input_values * (rstd * 0.25)[:, None] * weight_values[None, :]
    )
    if GATE_LOAD_STAGE == "before_output":
        gate_values = tl.load(
            gate_ptr + offsets, mask=mask, other=padding_value
        ).to(tl.float32)
    tl.store(
        output_ptr + offsets,
        _apply_gate(affine_values, gate_values, GATE_ACTIVATION, True),
        mask=mask,
    )


@triton.jit
def _safe_rsqrt(variance, eps, FP64_RSQRT: tl.constexpr):
    if FP64_RSQRT:
        return tl.rsqrt((variance + eps).to(tl.float64)).to(tl.float32)
    return tl.rsqrt(variance + eps)


@triton.jit
def _load_input_with_residual(
    input_row, residual_row, col_offsets, mask, HAS_RESIDUAL: tl.constexpr
):
    input_values = tl.load(input_row + col_offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_RESIDUAL:
        input_values = input_values + tl.load(
            residual_row + col_offsets, mask=mask, other=0.0
        ).to(tl.float32)
    return input_values


@triton.jit
def _layer_norm_gated_fallback_kernel(
    input_ptr,
    gate_ptr,
    weight_ptr,
    bias_ptr,
    residual_ptr,
    output_ptr,
    mean_ptr,
    rstd_ptr,
    residual_out_ptr,
    input_row_stride,
    gate_row_stride,
    residual_row_stride,
    output_row_stride,
    residual_out_row_stride,
    width,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    SAVE_RESIDUAL: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    GATE_ACTIVATION: tl.constexpr,
    FP64_RSQRT: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    input_row, gate_row, output_row = (
        input_ptr + row * input_row_stride,
        gate_ptr + row * gate_row_stride,
        output_ptr + row * output_row_stride,
    )
    if HAS_RESIDUAL:
        residual_ptr += row * residual_row_stride
    residual_out_row = residual_out_ptr + row * residual_out_row_stride
    inverse_width = 1.0 / width
    quarter_scale_norm: tl.constexpr = (GATE_ACTIVATION != "none") and (
        not HAS_BIAS
    )

    if SINGLE_PASS:
        col_offsets = tl.arange(0, BLOCK_COLS)
        mask = col_offsets < width
        input_values = _load_input_with_residual(
            input_row, residual_ptr, col_offsets, mask, HAS_RESIDUAL
        )
        if SAVE_RESIDUAL:
            tl.store(residual_out_row + col_offsets, input_values, mask=mask)
        if IS_RMS_NORM:
            centered = input_values
        else:
            mean = tl.sum(input_values, axis=0) * inverse_width
            tl.store(mean_ptr + row, mean)
            centered = tl.where(mask, input_values - mean, 0.0)
        rstd = _safe_rsqrt(
            tl.sum(centered * centered, axis=0) * inverse_width,
            eps,
            FP64_RSQRT,
        )
        tl.store(rstd_ptr + row, rstd)
        affine_values = centered * (
            rstd * 0.25 if quarter_scale_norm else rstd
        )
        if HAS_WEIGHT:
            affine_values = affine_values * tl.load(
                weight_ptr + col_offsets, mask=mask, other=0.0
            ).to(tl.float32)
        if HAS_BIAS:
            affine_values = affine_values + tl.load(
                bias_ptr + col_offsets, mask=mask, other=0.0
            ).to(tl.float32)
        if GATE_ACTIVATION != "none":
            gate_values = tl.load(
                gate_row + col_offsets, mask=mask, other=0.0
            ).to(tl.float32)
            affine_values = _apply_gate(
                affine_values, gate_values, GATE_ACTIVATION, quarter_scale_norm
            )
        tl.store(output_row + col_offsets, affine_values, mask=mask)
    else:
        mean = 0.0
        if not IS_RMS_NORM:
            column_sums = tl.zeros((BLOCK_COLS,), dtype=tl.float32)
            for col_start in range(0, width, BLOCK_COLS):
                col_offsets = col_start + tl.arange(0, BLOCK_COLS)
                mask = col_offsets < width
                input_values = _load_input_with_residual(
                    input_row, residual_ptr, col_offsets, mask, HAS_RESIDUAL
                )
                if SAVE_RESIDUAL:
                    tl.store(
                        residual_out_row + col_offsets, input_values, mask=mask
                    )
                column_sums += input_values
            mean = tl.sum(column_sums, axis=0) * inverse_width
            tl.store(mean_ptr + row, mean)

        column_square_sums = tl.zeros((BLOCK_COLS,), dtype=tl.float32)
        for col_start in range(0, width, BLOCK_COLS):
            col_offsets = col_start + tl.arange(0, BLOCK_COLS)
            mask = col_offsets < width
            input_values = _load_input_with_residual(
                input_row, residual_ptr, col_offsets, mask, HAS_RESIDUAL
            )
            if IS_RMS_NORM and SAVE_RESIDUAL:
                tl.store(
                    residual_out_row + col_offsets, input_values, mask=mask
                )
            centered = (
                input_values
                if IS_RMS_NORM
                else tl.where(mask, input_values - mean, 0.0)
            )
            column_square_sums += centered * centered

        rstd = _safe_rsqrt(
            tl.sum(column_square_sums, axis=0) * inverse_width, eps, FP64_RSQRT
        )
        tl.store(rstd_ptr + row, rstd)
        scale = rstd * 0.25 if quarter_scale_norm else rstd

        for col_start in range(0, width, BLOCK_COLS):
            col_offsets = col_start + tl.arange(0, BLOCK_COLS)
            mask = col_offsets < width
            input_values = _load_input_with_residual(
                input_row, residual_ptr, col_offsets, mask, HAS_RESIDUAL
            )
            affine_values = (
                input_values if IS_RMS_NORM else (input_values - mean)
            ) * scale
            if HAS_WEIGHT:
                affine_values = affine_values * tl.load(
                    weight_ptr + col_offsets, mask=mask, other=0.0
                ).to(tl.float32)
            if HAS_BIAS:
                affine_values = affine_values + tl.load(
                    bias_ptr + col_offsets, mask=mask, other=0.0
                ).to(tl.float32)
            if GATE_ACTIVATION != "none":
                gate_values = tl.load(
                    gate_row + col_offsets, mask=mask, other=0.0
                ).to(tl.float32)
                affine_values = _apply_gate(
                    affine_values,
                    gate_values,
                    GATE_ACTIVATION,
                    quarter_scale_norm,
                )
            tl.store(output_row + col_offsets, affine_values, mask=mask)


def _select_tle_2d_config(num_rows, width, element_bytes, use_eight_row_tile):
    """Choose a wave layout that keeps each row reduction in registers."""
    if use_eight_row_tile:
        # Four columns per lane, two rows per wave, four waves per block.
        return 8, 4, 2, 32, 4

    cols_per_thread = _VECTOR_BYTES // element_bytes
    if width * element_bytes < _WAVE_BYTES:
        lanes_per_wave_cols = min(_WAVE_SIZE, width // cols_per_thread)
        lanes_per_wave_rows = _WAVE_SIZE // lanes_per_wave_cols
        if num_rows <= 4096:
            num_warps = 4 if lanes_per_wave_rows == 2 else 2
        else:
            num_warps = 2 if lanes_per_wave_rows == 2 else 4
    else:
        lanes_per_wave_rows = 1
        lanes_per_wave_cols = _WAVE_SIZE
        num_warps = 4 if num_rows <= 512 else 2

    block_rows = lanes_per_wave_rows * num_warps
    return (
        block_rows,
        cols_per_thread,
        lanes_per_wave_rows,
        lanes_per_wave_cols,
        num_warps,
    )


def _launch_gated_rms(x, gate, weight, output, rstd, gate_activation, eps):
    num_rows, width = x.shape
    element_bytes = x.element_size()
    row_bytes = width * element_bytes
    use_tle = (
        _selected_version == "v1"
        and num_rows > 64
        and row_bytes <= 2048
        and _supports_tle_layout(x.device)
    )
    if use_tle:
        # The 16-row layout loses throughput near 32K rows for BF16 prefill.
        use_eight_row_tile = (
            width == 128
            and element_bytes == 2
            and (
                num_rows <= 4096
                or (x.dtype == torch.bfloat16 and num_rows >= 30 * 1024)
            )
        )
        (
            block_rows,
            cols_per_thread,
            lanes_per_wave_rows,
            lanes_per_wave_cols,
            num_warps,
        ) = _select_tle_2d_config(
            num_rows, width, element_bytes, use_eight_row_tile
        )
        load_weight_before_norm = row_bytes < _WAVE_BYTES
        load_gate_before_norm = load_weight_before_norm and (
            x.dtype == torch.float16
            or (element_bytes == 2 and num_rows <= 4096)
            or use_eight_row_tile
        )
        gate_load_stage = (
            "before_reduction" if load_gate_before_norm else "before_output"
        )
    else:
        cols_per_thread = lanes_per_wave_rows = lanes_per_wave_cols = 0
        gate_load_stage = "before_output"
        if row_bytes < _WAVE_BYTES:
            if num_rows <= 64:
                block_rows, num_warps = 1, 1
            elif num_rows <= 4096:
                block_rows, num_warps = 8, 4
            else:
                block_rows = min(4096 // row_bytes, 16)
                num_warps = 4 if block_rows * width >= 2048 else 2
            load_weight_before_norm = block_rows > 1
            if load_weight_before_norm and element_bytes == 2:
                gate_load_stage = "before_rstd_store"
        else:
            block_rows = 1
            num_warps = min(row_bytes // _WAVE_BYTES, 8)
            load_weight_before_norm = element_bytes == 2

    if block_rows == 1 and not use_tle:
        _rms_gated_1d_fast_kernel[(num_rows,)](
            x,
            gate,
            weight,
            output,
            rstd,
            eps,
            GATE_ACTIVATION=gate_activation,
            BLOCK_COLS=width,
            LOAD_WEIGHT_BEFORE_NORM=load_weight_before_norm,
            num_warps=num_warps,
        )
        return

    _rms_gated_2d_fast_kernel[(triton.cdiv(num_rows, block_rows),)](
        x,
        gate,
        weight,
        output,
        rstd,
        num_rows,
        eps,
        GATE_ACTIVATION=gate_activation,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=width,
        USE_TLE=use_tle,
        COLS_PER_THREAD=cols_per_thread,
        LANES_PER_WAVE_ROWS=lanes_per_wave_rows,
        LANES_PER_WAVE_COLS=lanes_per_wave_cols,
        WAVES_PER_BLOCK_ROWS=num_warps,
        FULL_ROW_TILES=(num_rows % block_rows == 0),
        LOAD_WEIGHT_BEFORE_NORM=load_weight_before_norm,
        GATE_LOAD_STAGE=gate_load_stage,
        num_warps=num_warps,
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
):
    """Gated LayerNorm / RMSNorm forward pass (Hygon v0 Triton / v1 TLE)."""
    num_rows, width = x.shape
    element_bytes = x.element_size()
    if width > 65536 // element_bytes:
        raise RuntimeError(
            "This layer norm doesn't support feature dim >= 64KB."
        )
    assert g.shape == (num_rows, width), "gate shape mismatch"
    if residual is not None:
        assert residual.shape == (num_rows, width), "residual shape mismatch"
        residual_dtype = residual.dtype
    if weight is not None:
        assert weight.shape == (width,), "weight shape mismatch"
    if bias is not None:
        assert bias.shape == (width,), "bias shape mismatch"

    save_residual = residual is not None or (
        residual_dtype is not None and residual_dtype != x.dtype
    )
    output = (
        x
        if out_dtype is None
        else x.new_empty((num_rows, width), dtype=out_dtype)
    )
    rstd = x.new_empty((num_rows,), dtype=torch.float32)

    residual_out = (
        x.new_empty((num_rows, width), dtype=residual_dtype)
        if save_residual
        else x
    )
    mean = (
        None if is_rms_norm else x.new_empty((num_rows,), dtype=torch.float32)
    )
    if num_rows == 0:
        return output, mean, rstd, residual_out

    # Fast path: contiguous power-of-2 RMSNorm + weight + gate, normal eps.
    gate_activation = _GATE_ACTIVATIONS.get(activation, "none")
    eps = float(eps)
    if (
        is_rms_norm
        and weight is not None
        and bias is None
        and not save_residual
        and gate_activation != "none"
        and eps >= _MIN_FP32_RSQRT_EPS
        and 64 <= width <= _SINGLE_PASS_MAX_WIDTH
        and (width & (width - 1)) == 0
        and (num_rows * width) < 0x7FFFFFFF
        and x.is_contiguous()
        and g.is_contiguous()
        and weight.is_contiguous()
    ):
        _launch_gated_rms(x, g, weight, output, rstd, gate_activation, eps)
        return output, mean, rstd, residual_out

    if x.stride(1) != 1:
        raise RuntimeError("x must be contiguous along the last dimension.")
    if g.stride(1) != 1:
        g = g.contiguous()
    if weight is not None and weight.stride(0) != 1:
        weight = weight.contiguous()
    if bias is not None and bias.stride(0) != 1:
        bias = bias.contiguous()
    if residual is not None and residual.stride(1) != 1:
        residual = residual.contiguous()

    padded_width = max(triton.next_power_of_2(width), 64)
    single_pass = padded_width <= _SINGLE_PASS_MAX_WIDTH
    block_cols = padded_width if single_pass else 2048
    num_warps = min(max((block_cols * element_bytes) // _WAVE_BYTES, 1), 8)
    _layer_norm_gated_fallback_kernel[(num_rows,)](
        x,
        g,
        weight,
        bias,
        residual,
        output,
        mean,
        rstd,
        residual_out,
        x.stride(0),
        g.stride(0),
        residual.stride(0) if residual is not None else 0,
        output.stride(0),
        residual_out.stride(0),
        width,
        eps,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        HAS_RESIDUAL=residual is not None,
        SAVE_RESIDUAL=save_residual,
        IS_RMS_NORM=is_rms_norm,
        GATE_ACTIVATION=gate_activation,
        FP64_RSQRT=(eps < _MIN_FP32_RSQRT_EPS),
        SINGLE_PASS=single_pass,
        BLOCK_COLS=block_cols,
        num_warps=num_warps,
    )
    return output, mean, rstd, residual_out


__all__ = ["layer_norm_gated_fwd"]

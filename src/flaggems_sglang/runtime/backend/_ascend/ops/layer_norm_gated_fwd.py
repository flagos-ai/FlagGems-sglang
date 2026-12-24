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

"""Ascend gated LayerNorm/RMSNorm (weighted RMS, resident, and streaming).

GET_FLAGGEMS_VERSION selects the implementation at import time:
default v1 enables the TLE async pipeline; set v0 to use plain Triton.
"""

import os

import torch
import triton
import triton.language as tl

_IMPL_VERSION = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
if _IMPL_VERSION not in ("v0", "v1"):
    raise ValueError(
        f"GET_FLAGGEMS_VERSION must be 'v0' or 'v1', got {_IMPL_VERSION!r}"
    )
if _IMPL_VERSION == "v1":
    try:
        import triton.experimental.tle.language as tle
    except ImportError as error:
        raise ImportError(
            "GET_FLAGGEMS_VERSION=v1 requires Triton TLE with Ascend DSA"
        ) from error
else:
    tle = None

_UB_BYTES = 192 * 1024
_FAST_PTRS = ("x_ptr", "g_ptr", "w_ptr", "out_ptr", "rstd_ptr", "res_out_ptr")
_FULL_PTRS = _FAST_PTRS + ("b_ptr", "res_ptr", "mean_ptr")
_STREAM_SCALARS = ("eps", "n_rows", "n_progs", "neg_one")
_FAST_SCALARS = ("n_rows", "n_tiles", "n_progs", "eps", "neg_one")
_TILE_SCALARS = ("n_rows", "n_cols", "n_waves", "n_progs", "eps", "neg_one")


@triton.jit
def _load_tile(ptr, mask, other, USE_TLE: tl.constexpr):
    if USE_TLE:
        return tle.load(ptr, mask, other=other, is_async=True).to(tl.float32)
    return tl.load(ptr, mask, other=other).to(tl.float32)


@triton.jit
def _apply_gate(norm, gate, ACT: tl.constexpr, neg_one):
    IS_SILU: tl.constexpr = ACT == "silu"
    if IS_SILU:
        norm = norm * gate
    if IS_SILU or ACT == "sigmoid":
        # Runtime -1.0 avoids an extra vector add in Ascend SIMD negation.
        norm = norm * (1.0 / (1.0 + tl.exp(gate * neg_one)))
    return norm


@triton.jit
def _load_chunk(x_ptr, res_ptr, off, mask, HAS_RES: tl.constexpr):
    vals = tl.load(x_ptr + off, mask, other=0.0).to(tl.float32)
    if HAS_RES:
        vals += tl.load(res_ptr + off, mask, other=0.0).to(tl.float32)
    return vals


@triton.jit(
    do_not_specialize=_STREAM_SCALARS,
    do_not_specialize_on_alignment=_FULL_PTRS,
)
def _stream_row_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    b_ptr,
    res_ptr,
    out_ptr,
    res_out_ptr,
    mean_ptr,
    rstd_ptr,
    eps,
    n_rows,
    n_progs,
    neg_one,
    N_COLS: tl.constexpr,
    CHUNK_C: tl.constexpr,
    IS_RMS: tl.constexpr,
    ACT: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    HAS_RES: tl.constexpr,
    SAVE_RES: tl.constexpr,
    INT64_IDX: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Two-pass streaming kernel for rows wider than UB capacity."""
    c_offs = tl.arange(0, CHUNK_C)
    pid = tl.program_id(0)
    n_chunks: tl.constexpr = tl.cdiv(N_COLS, CHUNK_C)

    for row in range(pid, n_rows, n_progs):
        r_idx = row.to(tl.int64) if INT64_IDX else row
        r_off = r_idx * N_COLS
        mean = 0.0
        sum_sq = 0.0
        count = 0.0
        sq_acc = tl.full((CHUNK_C,), 0.0, tl.float32)

        for ci in tl.range(0, n_chunks, 1, num_stages=NUM_STAGES):
            cols = ci * CHUNK_C + c_offs
            mask = cols < N_COLS
            chunk = _load_chunk(x_ptr, res_ptr, r_off + cols, mask, HAS_RES)
            if SAVE_RES:
                tl.store(res_out_ptr + r_off + cols, chunk, mask)
            if IS_RMS:
                sq_acc += chunk * chunk
            else:
                cnt = tl.minimum(CHUNK_C, N_COLS - ci * CHUNK_C).to(tl.float32)
                c_mean = tl.sum(chunk, 0) / cnt
                centered = tl.where(mask, chunk - c_mean, 0.0)
                c_sq = tl.sum(centered * centered, 0)
                if ci == 0:
                    mean, sum_sq, count = c_mean, c_sq, cnt
                else:
                    total = count + cnt
                    delta = c_mean - mean
                    mean += delta * (cnt / total)
                    sum_sq += c_sq + delta * delta * (count * cnt / total)
                    count = total

        if IS_RMS:
            sum_sq = tl.sum(sq_acc, 0)
        else:
            tl.store(mean_ptr + r_idx, mean)
        rstd = 1.0 / tl.sqrt(sum_sq / N_COLS + eps)
        tl.store(rstd_ptr + r_idx, rstd)

        for ci in tl.range(0, n_chunks, 1, num_stages=NUM_STAGES):
            cols = ci * CHUNK_C + c_offs
            mask = cols < N_COLS
            vals = _load_chunk(x_ptr, res_ptr, r_off + cols, mask, HAS_RES)
            norm = vals * rstd if IS_RMS else (vals - mean) * rstd
            if HAS_W:
                norm *= tl.load(w_ptr + cols, mask).to(tl.float32)
            if HAS_B:
                norm += tl.load(b_ptr + cols, mask).to(tl.float32)
            gate = tl.load(g_ptr + r_off + cols, mask, other=0.0).to(
                tl.float32
            )
            tl.store(
                out_ptr + r_off + cols,
                _apply_gate(norm, gate, ACT, neg_one),
                mask,
            )


@triton.jit(
    do_not_specialize=_FAST_SCALARS,
    do_not_specialize_on_alignment=_FAST_PTRS,
)
def _fast_rms_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    res_out_ptr,
    n_rows,
    n_tiles,
    n_progs,
    eps,
    neg_one,
    N_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ACT: tl.constexpr,
    USE_TLE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    INT64_IDX: tl.constexpr,
):
    """Dense weighted RMSNorm reusing weights across tiles per core."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    if USE_TLE:
        w = tl.load(w_ptr + cols, cols < N_COLS, other=0.0).to(tl.float32)

    for tid in tl.range(pid, n_tiles, n_progs, num_stages=NUM_STAGES):
        t_idx = tid.to(tl.int64) if INT64_IDX else tid
        rows = t_idx * BLOCK_R + tl.arange(0, BLOCK_R)
        offs = rows[:, None] * N_COLS + cols[None, :]
        other: tl.constexpr = 0.0 if USE_TLE or BLOCK_C != N_COLS else None
        if USE_TLE:
            r_mask, t_mask = True, True
        else:
            r_mask = rows < n_rows
            t_mask = r_mask[:, None] & (cols[None, :] < N_COLS)
        vals = _load_tile(x_ptr + offs, t_mask, other, USE_TLE)
        if USE_TLE and NUM_STAGES > 1:
            gate = _load_tile(g_ptr + offs, t_mask, 0.0, USE_TLE)
        if res_out_ptr is not None:
            tl.store(res_out_ptr + offs, vals, t_mask)
        rstd = tl.rsqrt(tl.sum(vals * vals, 1) * (1.0 / N_COLS) + eps)
        tl.store(rstd_ptr + rows, rstd, r_mask)
        if not USE_TLE:
            w = tl.load(w_ptr + cols, cols < N_COLS, other=0.0).to(tl.float32)
        norm = vals * rstd[:, None] * w[None, :]
        if not (USE_TLE and NUM_STAGES > 1):
            gate = _load_tile(g_ptr + offs, t_mask, 0.0, USE_TLE)
        tl.store(out_ptr + offs, _apply_gate(norm, gate, ACT, neg_one), t_mask)


@triton.jit(
    do_not_specialize=_TILE_SCALARS,
    do_not_specialize_on_alignment=_FULL_PTRS,
)
def _row_tile_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    b_ptr,
    res_ptr,
    out_ptr,
    res_out_ptr,
    mean_ptr,
    rstd_ptr,
    n_rows,
    n_cols,
    n_waves,
    n_progs,
    eps,
    neg_one,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    IS_RMS: tl.constexpr,
    ACT: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    HAS_RES: tl.constexpr,
    SAVE_RES: tl.constexpr,
    INT64_IDX: tl.constexpr,
):
    """General full-row resident kernel supporting residual, bias, and LN."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    c_mask = cols < n_cols
    base_pid = pid.to(tl.int64) if INT64_IDX else pid
    for wave in range(n_waves):
        w_idx = wave.to(tl.int64) if INT64_IDX else wave
        rows = (base_pid + w_idx * n_progs) * BLOCK_R + tl.arange(0, BLOCK_R)
        offs = rows[:, None] * n_cols + cols[None, :]
        r_mask = rows < n_rows
        t_mask = r_mask[:, None] & c_mask[None, :]
        vals = tl.load(x_ptr + offs, t_mask, other=0.0).to(tl.float32)
        if HAS_RES:
            vals += tl.load(res_ptr + offs, t_mask, other=0.0).to(tl.float32)
        if SAVE_RES:
            tl.store(res_out_ptr + offs, vals, t_mask)
        if not IS_RMS:
            mean = tl.sum(vals, 1) / n_cols
            tl.store(mean_ptr + rows, mean, r_mask)
            vals = tl.where(c_mask[None, :], vals - mean[:, None], 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(vals * vals, 1) / n_cols + eps)
        tl.store(rstd_ptr + rows, rstd, r_mask)
        norm = vals * rstd[:, None]
        if HAS_W:
            norm *= tl.load(w_ptr + cols, c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
        if HAS_B:
            norm += tl.load(b_ptr + cols, c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
        gate = tl.load(g_ptr + offs, t_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, _apply_gate(norm, gate, ACT, neg_one), t_mask)


def _ub_row_budget(block_c, weighted_rms):
    vec_bytes = triton.cdiv(block_c * 4, 32) * 32
    max_res = max(1, _UB_BYTES // (vec_bytes * (3 if weighted_rms else 6)))
    return max_res, 1 << (max_res.bit_length() - 1)


def _validate_inputs(x, g, weight, bias, residual):
    n_rows, n_cols = x.shape
    if g.shape != x.shape:
        raise ValueError("g.shape must match x.shape")
    for name, tensor in (
        ("x", x),
        ("g", g),
        ("weight", weight),
        ("bias", bias),
        ("residual", residual),
    ):
        if tensor is not None and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if weight is not None:
        assert weight.shape == (n_cols,)
    if bias is not None:
        assert bias.shape == (n_cols,)
    if residual is not None:
        assert residual.shape == (n_rows, n_cols)
    if n_cols > 65536 // x.element_size():
        raise RuntimeError(
            "This layer norm doesn't support feature dim >= 64KB."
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
    _validate_inputs(x, g, weight, bias, residual)
    n_rows, n_cols = x.shape
    if residual is not None:
        residual_dtype = residual.dtype

    output = x if out_dtype is None else torch.empty_like(x, dtype=out_dtype)
    save_res = residual is not None or residual_dtype not in (None, x.dtype)
    res_out = torch.empty_like(x, dtype=residual_dtype) if save_res else None
    rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    mean = None if is_rms_norm else torch.empty_like(rstd)
    outputs = (output, mean, rstd, res_out if save_res else x)
    if n_rows == 0:
        return outputs

    act = "silu" if activation == "swish" else activation
    n_cores = triton.runtime.driver.active.utils.get_device_properties(
        x.device.index
    )["num_vectorcore"]
    int64_idx = n_rows * n_cols >= 2**31
    std_dtypes = (
        output.dtype == x.dtype
        and (weight is None or weight.dtype == x.dtype)
        and (bias is None or bias.dtype == x.dtype)
        and residual_dtype in (None, x.dtype, torch.float32)
    )
    max_res_cols = (
        (_UB_BYTES - 12 * 1024) // 10 if std_dtypes else _UB_BYTES // 24
    )
    if n_cols > max_res_cols:
        chunk_c, stages = (
            (4096, 2)
            if std_dtypes and is_rms_norm
            else (8192 if std_dtypes else 1024, 1)
        )
        n_progs = min(n_rows, n_cores)
        _stream_row_kernel[(n_progs,)](
            x,
            g,
            weight,
            bias,
            residual,
            output,
            res_out,
            mean,
            rstd,
            float(eps),
            n_rows,
            n_progs,
            -1.0,
            N_COLS=n_cols,
            CHUNK_C=chunk_c,
            IS_RMS=is_rms_norm,
            ACT=act,
            HAS_W=weight is not None,
            HAS_B=bias is not None,
            HAS_RES=residual is not None,
            SAVE_RES=save_res,
            INT64_IDX=int64_idx,
            NUM_STAGES=stages,
            num_warps=4,
            num_stages=stages,
            multibuffer=stages > 1,
        )
        return outputs

    padded = triton.next_power_of_2(max(1, n_cols))
    avoid_pad = n_cols > _UB_BYTES // 24 or 2 * (padded - n_cols) >= n_cols
    block_c = n_cols if n_cols and avoid_pad else padded
    weighted_rms = (
        is_rms_norm
        and std_dtypes
        and weight is not None
        and weight.dtype == g.dtype == x.dtype
        and bias is None
        and residual is None
        and (out_dtype is not None or not torch._C._overlaps(x, weight))
    )
    if weighted_rms and block_c * 12 <= _UB_BYTES:
        max_res, max_br = _ub_row_budget(block_c, True)
        if n_rows == 1:
            block_r = 1
        elif n_rows <= 4 * n_cores and block_c >= 512:
            block_r = min(max_br, 8)
        elif n_rows <= 32 * n_cores:
            block_r = min(max_br, 32)
        else:
            block_r = min(max_br, 128)
        single_buf = x.dtype != torch.float32 and max_res // 8 == 1
        tle_stages = 2 if block_r >= 2 and not single_buf else 1
        tle_r = block_r // tle_stages
        use_tle = (
            _IMPL_VERSION == "v1"
            and n_cols == padded
            and n_rows % tle_r == 0
            and not int64_idx
            and triton.cdiv(n_rows, block_r) > n_cores
        )
        stages, tile_r = (tle_stages, tle_r) if use_tle else (1, block_r)
        n_tiles = triton.cdiv(n_rows, tile_r)
        n_progs = min(n_tiles, n_cores)
        _fast_rms_kernel[(n_progs,)](
            x,
            g,
            weight,
            output,
            rstd,
            res_out,
            n_rows,
            n_tiles,
            n_progs,
            float(eps),
            -1.0,
            N_COLS=n_cols,
            BLOCK_R=tile_r,
            BLOCK_C=block_c,
            ACT=act,
            USE_TLE=use_tle,
            NUM_STAGES=stages,
            INT64_IDX=int64_idx,
            num_warps=4,
            num_stages=stages,
            multibuffer=stages > 1,
        )
    else:
        tile_c = min(padded, triton.cdiv(block_c, 32) * 32)
        _, max_br = _ub_row_budget(tile_c, False)
        block_r = min(max_br, 8)
        n_progs = min(triton.cdiv(n_rows, block_r), n_cores)
        n_waves = triton.cdiv(n_rows, block_r * n_progs)
        _row_tile_kernel[(n_progs,)](
            x,
            g,
            weight,
            bias,
            residual,
            output,
            res_out,
            mean,
            rstd,
            n_rows,
            n_cols,
            n_waves,
            n_progs,
            float(eps),
            -1.0,
            BLOCK_R=block_r,
            BLOCK_C=tile_c,
            IS_RMS=is_rms_norm,
            ACT=act,
            HAS_W=weight is not None,
            HAS_B=bias is not None,
            HAS_RES=residual is not None,
            SAVE_RES=save_res,
            INT64_IDX=int64_idx,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    return outputs


__all__ = ["layer_norm_gated_fwd"]

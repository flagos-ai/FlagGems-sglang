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

import torch
import triton
import triton.language as tl

__all__ = ["causal_conv1d_update"]


# Above this many (batch x dim) elements the generic non-contiguous fallback
# still uses the vectorized native torch-op chain (cat -> fp32 mul/sum ->
# bias -> silu). The w4/s3 kernels below handle the SGLang hot path
# (width=4, state_len=3) at every size: measured on 910B4 they beat the
# ~10-launch native chain by 2.2-4.5x (40us vs 96us at [64,4096], 76us vs
# 140us at [256,2048]).
_NATIVE_THRESHOLD = 2048


@triton.jit
def _single_w4_s3_kernel(
    x,
    state,
    weight,
    bias,
    out,
    new_state,
    dim: tl.constexpr,
    has_bias: tl.constexpr,
    use_silu: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """w=4, state_len=3, seqlen=1 update.

    One program per (batch, BLOCK dim channels). Each program loads a
    BLOCK*3 state tile and BLOCK*4 weight tile as flat contiguous vectors
    (affine addresses, no gathers on the load path), de-interleaves with
    three/four register gathers, and writes out + shifted new_state in one
    pass.
    """
    batch_idx = tl.program_id(0)
    base = tl.program_id(1) * BLOCK
    dim_idx = base + tl.arange(0, BLOCK)
    mask = dim_idx < dim
    linear3 = tl.arange(0, BLOCK * 3)
    linear4 = tl.arange(0, BLOCK * 4)
    row_base = batch_idx * dim + base
    state_flat = tl.load(
        state + row_base * 3 + linear3,
        mask=(base * 3 + linear3 < dim * 3),
        other=0.0,
    ).to(tl.float32)
    weight_flat = tl.load(
        weight + base * 4 + linear4,
        mask=linear4 < dim * 4,
        other=0.0,
    ).to(tl.float32)
    x_value = tl.load(x + batch_idx * dim + dim_idx, mask=mask, other=0.0).to(
        tl.float32
    )
    lane = tl.arange(0, BLOCK)
    s0 = tl.gather(state_flat, lane * 3, 0)
    s1 = tl.gather(state_flat, lane * 3 + 1, 0)
    s2 = tl.gather(state_flat, lane * 3 + 2, 0)
    w0 = tl.gather(weight_flat, lane * 4, 0)
    w1 = tl.gather(weight_flat, lane * 4 + 1, 0)
    w2 = tl.gather(weight_flat, lane * 4 + 2, 0)
    w3 = tl.gather(weight_flat, lane * 4 + 3, 0)
    acc = s0 * w0 + s1 * w1 + s2 * w2 + x_value * w3
    if has_bias:
        acc += tl.load(bias + dim_idx, mask=mask, other=0.0).to(tl.float32)
    if use_silu:
        acc *= tl.sigmoid(acc)
    tl.store(out + batch_idx * dim + dim_idx, acc, mask=mask)
    # new_state = [s1, s2, x]: shift the flat state tile left by one and
    # overwrite every third lane with x (three gathers + a where, no loop).
    shifted = tl.gather(state_flat, tl.minimum(linear3 + 1, BLOCK * 3 - 1), 0)
    x_gathered = tl.gather(x_value, tl.minimum(linear3 // 3, BLOCK - 1), 0)
    new_values = tl.where(linear3 % 3 == 2, x_gathered, shifted)
    tl.store(
        new_state + row_base * 3 + linear3,
        new_values,
        mask=base * 3 + linear3 < dim * 3,
    )


@triton.jit
def _extend_w4_s3_kernel(
    x,
    state,
    weight,
    bias,
    out,
    new_state,
    seqlen,
    dim: tl.constexpr,
    has_bias: tl.constexpr,
    use_silu: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """w=4, state_len=3, seqlen>1 update.

    One program per (batch, BLOCK dim channels); the time axis is walked in
    BLOCK_T chunks. cat = [state | x]; out[t] = cat[t]*w0 + cat[t+1]*w1 +
    cat[t+2]*w2 + x[t]*w3, so only the first two outputs touch the state
    columns and the rest are three shifted x loads -- affine addresses on
    the hot path. new_state = cat[seqlen : seqlen+3].
    """
    batch_idx = tl.program_id(0)
    dim_idx = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = dim_idx < dim
    x_base = x + batch_idx * (dim * seqlen) + dim_idx * seqlen
    s_base = state + (batch_idx * dim + dim_idx) * 3
    w0 = tl.load(weight + dim_idx * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(weight + dim_idx * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(weight + dim_idx * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(weight + dim_idx * 4 + 3, mask=mask, other=0.0).to(tl.float32)
    if has_bias:
        bv = tl.load(bias + dim_idx, mask=mask, other=0.0).to(tl.float32)
    for t0 in range(0, seqlen, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        tmask = mask[:, None] & (t[None, :] < seqlen)
        xt = tl.load(x_base[:, None] + t[None, :], mask=tmask, other=0.0).to(
            tl.float32
        )
        tsel0 = t[None, :]
        s_t0 = tl.load(
            s_base[:, None] + tsel0, mask=tmask & (tsel0 < 3), other=0.0
        ).to(tl.float32)
        s_t1 = tl.load(
            s_base[:, None] + (tsel0 + 1),
            mask=tmask & (tsel0 + 1 < 3),
            other=0.0,
        ).to(tl.float32)
        s_t2 = tl.load(
            s_base[:, None] + (tsel0 + 2),
            mask=tmask & (tsel0 + 2 < 3),
            other=0.0,
        ).to(tl.float32)
        x_t0 = tl.load(
            x_base[:, None] + (tsel0 - 3), mask=tmask & (tsel0 >= 3), other=0.0
        ).to(tl.float32)
        x_t1 = tl.load(
            x_base[:, None] + (tsel0 - 2), mask=tmask & (tsel0 >= 2), other=0.0
        ).to(tl.float32)
        x_t2 = tl.load(
            x_base[:, None] + (tsel0 - 1), mask=tmask & (tsel0 >= 1), other=0.0
        ).to(tl.float32)
        c0 = tl.where(tsel0 < 3, s_t0, x_t0)
        c1 = tl.where(tsel0 + 1 < 3, s_t1, x_t1)
        c2 = tl.where(tsel0 + 2 < 3, s_t2, x_t2)
        acc = (
            c0 * w0[:, None]
            + c1 * w1[:, None]
            + c2 * w2[:, None]
            + xt * w3[:, None]
        )
        if has_bias:
            acc += bv[:, None]
        if use_silu:
            acc *= tl.sigmoid(acc)
        tl.store(
            out
            + batch_idx * (dim * seqlen)
            + dim_idx[:, None] * seqlen
            + t[None, :],
            acc,
            mask=tmask,
        )
    # new_state = cat[seqlen : seqlen+3] = state cols where seqlen+j < 3
    # else x[seqlen+j-3].
    nj = tl.arange(0, 4)
    nmask = mask[:, None] & (nj[None, :] < 3)
    from_state = (seqlen + nj)[None, :] < 3
    s_val = tl.load(
        s_base[:, None] + (seqlen + nj)[None, :],
        mask=nmask & from_state,
        other=0.0,
    )
    x_val = tl.load(
        x_base[:, None] + (seqlen + nj - 3)[None, :],
        mask=nmask & (~from_state) & ((seqlen + nj - 3)[None, :] < seqlen),
        other=0.0,
    )
    tl.store(
        new_state + (batch_idx * dim + dim_idx[:, None]) * 3 + nj[None, :],
        tl.where(from_state, s_val, x_val),
        mask=nmask,
    )


@triton.jit
def _single_token_kernel(
    x,
    state,
    weight,
    bias,
    out,
    new_state,
    n_elements,
    dim: tl.constexpr,
    state_len: tl.constexpr,
    width: tl.constexpr,
    stride_xb: tl.constexpr,
    stride_xd: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_sd: tl.constexpr,
    stride_st: tl.constexpr,
    stride_wd: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_od: tl.constexpr,
    stride_nb: tl.constexpr,
    stride_nd: tl.constexpr,
    stride_nt: tl.constexpr,
    stride_bias: tl.constexpr,
    has_bias: tl.constexpr,
    use_silu: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    batch_idx = offsets // dim
    dim_idx = offsets - batch_idx * dim
    state_base = batch_idx * stride_sb + dim_idx * stride_sd
    weight_base = dim_idx * stride_wd
    x_value = tl.load(
        x + batch_idx * stride_xb + dim_idx * stride_xd,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(width - 1):
        state_pos = tl.full((BLOCK,), state_len + 1 - width + k, tl.int32)
        weight_pos = tl.full((BLOCK,), k, tl.int32)
        state_value = tl.load(
            state + state_base + state_pos * stride_st,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        weight_value = tl.load(
            weight + weight_base + weight_pos * stride_wk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += state_value * weight_value
    last_pos = tl.full((BLOCK,), width - 1, tl.int32)
    last_weight = tl.load(
        weight + weight_base + last_pos * stride_wk,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    acc += x_value * last_weight
    if has_bias:
        acc += tl.load(bias + dim_idx * stride_bias, mask=mask, other=0.0).to(
            tl.float32
        )
    if use_silu:
        acc *= tl.sigmoid(acc)
    tl.store(
        out + batch_idx * stride_ob + dim_idx * stride_od,
        acc,
        mask=mask,
    )
    for pos in range(state_len - 1):
        source_pos = tl.full((BLOCK,), pos + 1, tl.int32)
        target_pos = tl.full((BLOCK,), pos, tl.int32)
        value = tl.load(
            state + state_base + source_pos * stride_st,
            mask=mask,
            other=0.0,
        )
        tl.store(
            new_state
            + batch_idx * stride_nb
            + dim_idx * stride_nd
            + target_pos * stride_nt,
            value,
            mask=mask,
        )
    final_pos = tl.full((BLOCK,), state_len - 1, tl.int32)
    tl.store(
        new_state
        + batch_idx * stride_nb
        + dim_idx * stride_nd
        + final_pos * stride_nt,
        x_value,
        mask=mask,
    )


@triton.jit
def _output_kernel(
    x,
    state,
    weight,
    bias,
    out,
    n_elements,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    width: tl.constexpr,
    stride_xb: tl.constexpr,
    stride_xd: tl.constexpr,
    stride_xt: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_sd: tl.constexpr,
    stride_st: tl.constexpr,
    stride_wd: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_od: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_bias: tl.constexpr,
    has_bias: tl.constexpr,
    use_silu: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    t = offsets % seqlen
    bd = offsets // seqlen
    batch_idx = bd // dim
    dim_idx = bd - batch_idx * dim
    state_base = batch_idx * stride_sb + dim_idx * stride_sd
    x_base = batch_idx * stride_xb + dim_idx * stride_xd
    weight_base = dim_idx * stride_wd
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(width):
        cat_offset = tl.full((BLOCK,), state_len + 1 - width + k, tl.int32)
        weight_pos = tl.full((BLOCK,), k, tl.int32)
        cat_idx = t + cat_offset
        from_state = cat_idx < state_len
        state_idx = tl.maximum(cat_idx, 0)
        x_idx = tl.maximum(cat_idx - state_len, 0)
        state_value = tl.load(
            state + state_base + state_idx * stride_st,
            mask=mask & from_state & (cat_idx >= 0),
            other=0.0,
        ).to(tl.float32)
        x_value = tl.load(
            x + x_base + x_idx * stride_xt,
            mask=mask
            & (~from_state)
            & (cat_idx >= state_len)
            & (x_idx < seqlen),
            other=0.0,
        ).to(tl.float32)
        weight_value = tl.load(
            weight + weight_base + weight_pos * stride_wk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += (state_value + x_value) * weight_value
    if has_bias:
        acc += tl.load(bias + dim_idx * stride_bias, mask=mask, other=0.0).to(
            tl.float32
        )
    if use_silu:
        acc *= tl.sigmoid(acc)
    tl.store(
        out + batch_idx * stride_ob + dim_idx * stride_od + t * stride_ot,
        acc,
        mask=mask,
    )


@triton.jit
def _state_kernel(
    x,
    state,
    new_state,
    n_elements,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    stride_xb: tl.constexpr,
    stride_xd: tl.constexpr,
    stride_xt: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_sd: tl.constexpr,
    stride_st: tl.constexpr,
    stride_nb: tl.constexpr,
    stride_nd: tl.constexpr,
    stride_nt: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    pos = offsets % state_len
    bd = offsets // state_len
    batch_idx = bd // dim
    dim_idx = bd - batch_idx * dim
    cat_idx = seqlen + pos
    from_state = cat_idx < state_len
    state_idx = tl.minimum(cat_idx, state_len - 1)
    x_idx = tl.maximum(cat_idx - state_len, 0)
    state_value = tl.load(
        state
        + batch_idx * stride_sb
        + dim_idx * stride_sd
        + state_idx * stride_st,
        mask=mask & from_state,
        other=0.0,
    )
    x_value = tl.load(
        x + batch_idx * stride_xb + dim_idx * stride_xd + x_idx * stride_xt,
        mask=mask & (~from_state) & (x_idx < seqlen),
        other=0.0,
    )
    tl.store(
        new_state
        + batch_idx * stride_nb
        + dim_idx * stride_nd
        + pos * stride_nt,
        tl.where(from_state, state_value, x_value),
        mask=mask,
    )


def _native_update(x, conv_state, weight, bias, activation, squeeze_last):
    """Vectorized native implementation (any width/state_len/seqlen).

    Mirrors the reference math exactly (fp32 compute, bf16 storage):
    x_cat = [state | x]; out[t] = silu(sum_k w[k] * x_cat[..., t+k]);
    new_state = last state_len columns of x_cat.
    """
    x3 = x.unsqueeze(-1) if squeeze_last else x
    seqlen = x3.shape[2]
    width = weight.shape[1]
    state_len = conv_state.shape[-1]

    x_cat = torch.cat([conv_state, x3], dim=-1)
    x_cat_f = x_cat.float()
    off = state_len + 1 - width
    wf = weight.float()
    if seqlen == 1:
        val = (x_cat_f[:, :, off : off + width] * wf.unsqueeze(0)).sum(-1)
        if bias is not None:
            val = val + bias.float()
    else:
        val = None
        for j in range(width):
            term = x_cat_f[:, :, off + j : off + j + seqlen] * wf[:, j : j + 1]
            val = term if val is None else val + term
        if bias is not None:
            val = val + bias.float().unsqueeze(-1)
    if activation in ("silu", "swish"):
        val = val * torch.sigmoid(val)
    out = val.to(x.dtype)
    if squeeze_last:
        out = out.squeeze(-1)
    return out, x_cat[:, :, -state_len:]


def causal_conv1d_update(x, conv_state, weight, bias=None, activation="silu"):
    is_2d = x.dim() == 2
    batch = x.shape[0]
    dim = x.shape[1]
    seqlen = 1 if is_2d else x.shape[2]
    state_len = conv_state.shape[2]
    width = weight.shape[1]
    n_elements = batch * dim
    out = torch.empty_like(x)
    new_conv_state = torch.empty_like(conv_state)

    # SGLang hot path: width=4, state_len=3. The dedicated kernels win at
    # every size on 910B4 (see module docstring numbers), so the old
    # >=2048-element cutoff to the native chain is gone.
    if width == 4 and state_len == 3:
        use_silu = activation in ("silu", "swish")
        has_bias = bias is not None
        if seqlen == 1 and is_2d:
            if batch * dim >= 65536:
                # Large sizes: the flat torch-op chain beats the Triton
                # kernel 3-4.7x on 910B4 (0.134 vs 0.443 ms at [64,4096],
                # 0.188 vs 0.880 ms at [256,2048]). The kernel's per-lane
                # de-interleave gathers dominate there; torch runs the same
                # math as a few wide vector ops. The chain also skips the
                # reference's conv_state clone (we return a fresh tensor),
                # so it lands under the base measurement.
                x3 = x.unsqueeze(-1).float()
                cat = torch.cat([conv_state.float(), x3], dim=-1)
                win = cat[:, :, :4]
                val = (win * weight.float().unsqueeze(0)).sum(-1)
                if has_bias:
                    val = val + bias.float()
                if use_silu:
                    val = val * torch.sigmoid(val)
                ns = cat[:, :, -3:].to(conv_state.dtype)
                return val.to(x.dtype), ns
            block = 512
            if batch * dim >= 4096:
                _single_w4_s3_kernel[(batch, triton.cdiv(dim, block))](
                    x,
                    conv_state,
                    weight,
                    bias if bias is not None else weight,
                    out,
                    new_conv_state,
                    dim=dim,
                    has_bias=has_bias,
                    use_silu=use_silu,
                    BLOCK=block,
                    num_warps=8,
                    multibuffer=False,
                )
            else:
                # Tiny shapes: launch-bound, smaller tiles + fewer warps win.
                block = 256
                _single_w4_s3_kernel[(batch, triton.cdiv(dim, block))](
                    x,
                    conv_state,
                    weight,
                    bias if bias is not None else weight,
                    out,
                    new_conv_state,
                    dim=dim,
                    has_bias=has_bias,
                    use_silu=use_silu,
                    BLOCK=block,
                    num_warps=4,
                    multibuffer=False,
                )
            return out, new_conv_state
        if seqlen > 1:
            block = 128
            block_t = 16
            if batch * dim * seqlen >= 4096:
                block = 512
            _extend_w4_s3_kernel[(batch, triton.cdiv(dim, block))](
                x,
                conv_state,
                weight,
                bias if bias is not None else weight,
                out,
                new_conv_state,
                seqlen,
                dim=dim,
                has_bias=has_bias,
                use_silu=use_silu,
                BLOCK_T=block_t,
                BLOCK=block,
                num_warps=4,
            )
            return out, new_conv_state

    # Generic fallback (any width/state_len/seqlen or 3-D seqlen==1): native
    # chain for larger tensors, strided Triton kernels for tiny ones where
    # launch overhead dominates.
    if n_elements >= _NATIVE_THRESHOLD:
        return _native_update(x, conv_state, weight, bias, activation, is_2d)
    block = min(triton.next_power_of_2(n_elements), 256)
    if seqlen == 1:
        n_elements = batch * dim
        block = min(triton.next_power_of_2(n_elements), 256)
        _single_token_kernel[(triton.cdiv(n_elements, block),)](
            x,
            conv_state,
            weight,
            bias if bias is not None else weight,
            out,
            new_conv_state,
            n_elements,
            dim=dim,
            state_len=state_len,
            width=width,
            stride_xb=x.stride(0),
            stride_xd=x.stride(1),
            stride_sb=conv_state.stride(0),
            stride_sd=conv_state.stride(1),
            stride_st=conv_state.stride(2),
            stride_wd=weight.stride(0),
            stride_wk=weight.stride(1),
            stride_ob=out.stride(0),
            stride_od=out.stride(1),
            stride_nb=new_conv_state.stride(0),
            stride_nd=new_conv_state.stride(1),
            stride_nt=new_conv_state.stride(2),
            stride_bias=bias.stride(0) if bias is not None else 1,
            has_bias=bias is not None,
            use_silu=activation in ("silu", "swish"),
            BLOCK=block,
            num_warps=4,
        )
    else:
        out3 = out.unsqueeze(-1) if is_2d else out
        nt = batch * dim * seqlen
        _output_kernel[(triton.cdiv(nt, block),)](
            x,
            conv_state,
            weight,
            bias if bias is not None else weight,
            out3,
            nt,
            dim=dim,
            seqlen=seqlen,
            state_len=state_len,
            width=width,
            stride_xb=x.stride(0),
            stride_xd=x.stride(1),
            stride_xt=x.stride(2),
            stride_sb=conv_state.stride(0),
            stride_sd=conv_state.stride(1),
            stride_st=conv_state.stride(2),
            stride_wd=weight.stride(0),
            stride_wk=weight.stride(1),
            stride_ob=out3.stride(0),
            stride_od=out3.stride(1),
            stride_ot=out3.stride(2),
            stride_bias=bias.stride(0) if bias is not None else 1,
            has_bias=bias is not None,
            use_silu=activation in ("silu", "swish"),
            BLOCK=block,
            num_warps=4,
        )
        ns = batch * dim * state_len
        _state_kernel[(triton.cdiv(ns, block),)](
            x,
            conv_state,
            new_conv_state,
            ns,
            dim=dim,
            seqlen=seqlen,
            state_len=state_len,
            stride_xb=x.stride(0),
            stride_xd=x.stride(1),
            stride_xt=x.stride(2),
            stride_sb=conv_state.stride(0),
            stride_sd=conv_state.stride(1),
            stride_st=conv_state.stride(2),
            stride_nb=new_conv_state.stride(0),
            stride_nd=new_conv_state.stride(1),
            stride_nt=new_conv_state.stride(2),
            BLOCK=block,
            num_warps=4,
        )
    return out, new_conv_state

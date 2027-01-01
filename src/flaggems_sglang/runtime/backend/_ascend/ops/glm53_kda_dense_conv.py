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

"""Single-sequence causal convolution over token-major KDA activations."""

import torch
import triton
import triton.language as tl

__all__ = ["glm53_kda_dense_conv"]


@triton.jit
def _window_input(
    x,
    state,
    positions,
    channels,
    active,
    cached,
    history_ready,
    width: tl.constexpr,
    history_stride: tl.constexpr,
    channel_stride: tl.constexpr,
    lag: tl.constexpr,
):
    source = positions - lag
    inputs = tl.load(
        x + source[:, None] * width + channels[None, :],
        active & (source[:, None] >= 0),
        0,
    ).to(tl.float32)
    if lag:
        history = tl.load(
            state
            + cached
            + (source[:, None] + 3) * history_stride
            + channels[None, :] * channel_stride,
            active & (source[:, None] < 0) & history_ready,
            0,
        ).to(tl.float32)
        inputs = tl.where(source[:, None] >= 0, inputs, history)
    return inputs


@triton.jit(do_not_specialize=["tokens", "tiles"])
def _dense_kda_conv(
    x,
    weights,
    bias,
    state,
    has_history,
    slot,
    output,
    tokens,
    tiles,
    width: tl.constexpr,
    w_channel: tl.constexpr,
    w_time: tl.constexpr,
    s_slot: tl.constexpr,
    s_channel: tl.constexpr,
    s_time: tl.constexpr,
    biased: tl.constexpr,
    tile_channels: tl.constexpr,
    tile_rows: tl.constexpr,
):
    channels = tl.program_id(0) * tile_channels + tl.arange(0, tile_channels)
    live = channels < width
    cached = tl.load(slot).to(tl.int64) * s_slot
    history_ready = tl.load(has_history) != 0
    w = weights + channels * w_channel
    w0 = tl.load(w, live, 0).to(tl.float32)
    w1 = tl.load(w + w_time, live, 0).to(tl.float32)
    w2 = tl.load(w + 2 * w_time, live, 0).to(tl.float32)
    w3 = tl.load(w + 3 * w_time, live, 0).to(tl.float32)
    if biased:
        b = tl.load(bias + channels, live, 0).to(tl.float32)
    for tile in range(tiles):
        row = tile * tile_rows + tl.arange(0, tile_rows)
        active = (row[:, None] < tokens) & live[None, :]
        x0 = _window_input(
            x,
            state,
            row,
            channels,
            active,
            cached,
            history_ready,
            width,
            s_time,
            s_channel,
            3,
        )
        x1 = _window_input(
            x,
            state,
            row,
            channels,
            active,
            cached,
            history_ready,
            width,
            s_time,
            s_channel,
            2,
        )
        x2 = _window_input(
            x,
            state,
            row,
            channels,
            active,
            cached,
            history_ready,
            width,
            s_time,
            s_channel,
            1,
        )
        x3 = _window_input(
            x,
            state,
            row,
            channels,
            active,
            cached,
            history_ready,
            width,
            s_time,
            s_channel,
            0,
        )
        conv = (
            x0 * w0[None, :]
            + x1 * w1[None, :]
            + x2 * w2[None, :]
            + x3 * w3[None, :]
        )
        if biased:
            conv = conv + b[None, :]
        conv = conv.to(tl.bfloat16).to(tl.float32)
        tl.store(
            output + row[:, None] * width + channels[None, :],
            conv * tl.sigmoid(conv),
            active,
        )
    # Each program owns these channels from the first history read to the final write.
    for step in tl.static_range(3):
        tail = tl.load(x + (tokens - 3 + step) * width + channels, live, 0)
        tl.store(
            state + cached + channels * s_channel + step * s_time, tail, live
        )


def glm53_kda_dense_conv(
    x, weight, bias, conv_states, has_initial_state, cache_indices
):
    """Compute a token-major four-tap convolution then SiLU and update state.

    x is [T, C] with T >= 3, weight is [C, 4], and the newest three raw
    inputs replace the selected [C, 3] slot. The device flag selects
    whether the old slot contributes to the causal prefix.
    """
    if (
        x.ndim != 2
        or x.shape[0] < 3
        or not x.shape[1]
        or x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or not x.is_contiguous()
    ):
        raise ValueError("expected token-major Ascend BF16 activations")
    tokens, channels = x.shape
    if (
        weight.shape != (channels, 4)
        or weight.dtype != x.dtype
        or conv_states.ndim != 3
        or conv_states.shape[1:] != (channels, 3)
        or conv_states.dtype != x.dtype
        or not conv_states.shape[0]
        or has_initial_state.numel() != 1
        or has_initial_state.dtype != torch.bool
        or cache_indices.numel() != 1
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or any(
            t.device != x.device
            for t in (weight, conv_states, has_initial_state, cache_indices)
        )
        or (
            bias is not None
            and (
                bias.shape != (channels,)
                or not bias.is_contiguous()
                or bias.device != x.device
                or bias.dtype != x.dtype
            )
        )
    ):
        raise ValueError("expected four taps and one valid device state slot")
    output = torch.empty_like(x)
    tile_channels, tile_rows = 64, 32
    tiles = triton.cdiv(tokens, tile_rows)
    with torch.npu.device(x.device):
        _dense_kda_conv[(triton.cdiv(channels, tile_channels),)](
            x,
            weight,
            x if bias is None else bias,
            conv_states,
            has_initial_state,
            cache_indices,
            output,
            tokens,
            tiles,
            channels,
            *weight.stride(),
            *conv_states.stride(),
            bias is not None,
            tile_channels,
            tile_rows,
            enable_fp_fusion=False,
        )
    return output

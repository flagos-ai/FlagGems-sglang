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

from flaggems_sglang.ops.topk_sigmoid import _mono

__all__ = ["moe_topk_from_router_logits", "moe_topk_from_sigmoid_scores"]


@triton.jit
def _select_experts(
    scores,
    bias,
    weights,
    indices,
    stride_row,
    stride_col,
    stride_bias,
    apply_sigmoid: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, 512)
    valid = columns < 288
    activation = tl.load(
        scores + row * stride_row + columns * stride_col, valid, other=0.0
    ).to(tl.float32)
    if apply_sigmoid:
        activation = tl.sigmoid(activation)
    correction = tl.load(bias + columns * stride_bias, valid, other=0.0)
    choice = activation + correction
    choice = tl.where(choice == 0, 0.0, choice)
    # Keep all FP32 score bits. The low bits prefer smaller IDs on exact ties.
    ordered_score = _mono(choice.to(tl.int32, bitcast=True)).to(tl.int64)
    key = (ordered_score << 9) | (511 - columns).to(tl.int64)
    key = tl.where(valid, key, -9223372036854775808)
    key = tl.sort(key, descending=True)
    order = (511 - (key & 511)).to(tl.int32)
    selected = (columns < 8) & (order < 288)
    if apply_sigmoid:
        chosen = tl.where(
            selected,
            tl.gather(activation, tl.where(selected, order, 0), 0),
            0.0,
        )
    else:
        chosen = tl.load(
            scores + row * stride_row + order * stride_col, selected, other=0.0
        )
    chosen = chosen / (tl.sum(chosen, axis=0) + 1.0e-20)
    tl.store(weights + row * 8 + columns, chosen, columns < 8)
    tl.store(indices + row * 8 + columns, order, columns < 8)


def moe_topk_from_sigmoid_scores(scores: torch.Tensor, bias: torch.Tensor):
    """Select eight experts from 288 FP32 sigmoid scores with a shared bias."""
    if (
        scores.ndim != 2
        or scores.shape[1] != 288
        or scores.dtype != torch.float32
        or bias.shape != (288,)
        or bias.dtype != torch.float32
        or bias.device != scores.device
        or not scores.is_contiguous()
        or not bias.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous FP32 scores and bias for 288 experts"
        )
    return _route(scores, bias, apply_sigmoid=False)


def moe_topk_from_router_logits(logits: torch.Tensor, bias: torch.Tensor):
    """Apply FP32 sigmoid and return normalized weights and stable top-eight IDs."""
    if (
        logits.ndim != 2
        or logits.shape[1] != 288
        or logits.dtype not in (torch.bfloat16, torch.float32)
        or bias.shape != (288,)
        or bias.dtype != torch.float32
        or bias.device != logits.device
    ):
        raise ValueError(
            "Expected BF16 or FP32 router logits and FP32 bias for 288 experts"
        )
    return _route(logits, bias, apply_sigmoid=True)


def _route(scores, bias, *, apply_sigmoid):
    rows = scores.shape[0]
    weights = scores.new_empty((rows, 8), dtype=torch.float32)
    indices = scores.new_empty((rows, 8), dtype=torch.int32)
    if rows:
        _select_experts[(rows,)](
            scores,
            bias,
            weights,
            indices,
            *scores.stride(),
            bias.stride(0),
            apply_sigmoid,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return weights, indices

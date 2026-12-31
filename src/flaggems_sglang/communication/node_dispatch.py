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

"""Unpack a BF16 activation and localize its TopK routes in one pass."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["row_words", "first_expert", "local_experts"])
def _unpack(
    packet,
    hidden,
    ids,
    weights,
    row_words,
    first_expert,
    local_experts,
    HWORDS: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    src = packet + row * row_words
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    payload = tl.load(src + cols, cols < HWORDS, other=0)
    tl.store(hidden + row * HWORDS + cols, payload, cols < HWORDS)
    if tile == 0:
        slot = tl.arange(0, K)
        expert = tl.load(src + HWORDS + slot)
        weight_bits = tl.load(src + HWORDS + K + slot)
        active = (expert >= first_expert) & (
            expert < first_expert + local_experts
        )
        tl.store(
            ids + row * K + slot, tl.where(active, expert - first_expert, -1)
        )
        tl.store(weights + row * K + slot, tl.where(active, weight_bits, 0))


def unpack_bf16(packet, hidden_size, topk, rank, slots):
    if (
        packet.dtype != torch.uint8
        or packet.ndim != 2
        or not packet.is_contiguous()
        or packet.storage_offset() % 4
        or hidden_size <= 0
        or hidden_size % 2
        or topk < 1
        or topk > 32
        or topk & (topk - 1)
        or slots < 1
        or rank < 0
        or packet.size(1) != hidden_size * 2 + 8 * topk
    ):
        raise ValueError("Unsupported BF16 activation and route packet layout")
    rows = packet.size(0)
    hidden = torch.empty(
        (rows, hidden_size), device=packet.device, dtype=torch.bfloat16
    )
    ids = torch.empty((rows, topk), device=packet.device, dtype=torch.int32)
    weights = torch.empty(
        (rows, topk), device=packet.device, dtype=torch.float32
    )
    if rows:
        words = packet.view(torch.int32)
        _unpack[(rows, triton.cdiv(hidden_size // 2, 1024))](
            words,
            hidden.view(torch.int32),
            ids,
            weights.view(torch.int32),
            words.stride(0),
            rank * slots,
            slots,
            hidden_size // 2,
            topk,
            1024,
            num_warps=4,
        )
    return hidden, ids, weights

# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(
    X,
    S,
    W,
    I,
    SR: tl.constexpr,
    SC: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    LOG_B: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, B)
    slots = tl.arange(0, BK)
    vals = tl.load(X + row * SR + cols * SC, cols < E, other=-float("inf")).to(
        tl.float32
    )
    bits = vals.to(tl.int32, bitcast=True)
    keys = tl.where(bits >= 0, bits, bits ^ 2147483647)
    keys = tl.where(vals == 0.0, 0, keys)
    peak = tl.max(keys, 0)
    limit: tl.constexpr = 4294967295 // B
    delta = peak.to(tl.uint32) - keys.to(tl.uint32)
    include = (delta <= limit) & (cols < E)
    packed = (limit - delta) * B | (B - 1 - cols).to(tl.uint32)
    packed = tl.where(include, packed, 0).to(tl.uint32)
    picked = tl.zeros((BK,), tl.uint32)
    active = packed
    for kk in tl.static_range(K):
        best = tl.max(active, 0)
        pos = tl.min(tl.where(active == best, cols, B), 0)
        picked = tl.where(slots == kk, best, picked)
        active = tl.where(cols == pos, 0, active)
    top = tl.min(picked, 0)
    picked_ids = (B - 1 - (picked & B - 1)).to(tl.int32)
    picked_keys = (peak.to(tl.uint32) - (limit - (picked >> LOG_B))).to(
        tl.int32
    )
    if top == 0:
        active_k = keys
        for k in tl.static_range(K):
            best_key = tl.max(active_k, 0)
            pos = tl.min(
                tl.where((active_k == best_key) & (cols < E), cols, B), 0
            )
            picked_ids = tl.where(slots == k, pos, picked_ids)
            picked_keys = tl.where(slots == k, best_key, picked_keys)
            active_k = tl.where(cols == pos, -2147483648, active_k)
    picked_bits = tl.where(
        picked_keys >= 0, picked_keys, picked_keys ^ 2147483647
    )
    best = picked_bits.to(tl.float32, bitcast=True)
    peak_bits = tl.where(peak >= 0, peak, peak ^ 2147483647)
    best_peak = peak_bits.to(tl.float32, bitcast=True)
    expo = tl.where(slots < K, tl.exp(best - best_peak), 0.0)
    weights = expo / tl.sum(expo, 0)
    weights *= tl.load(S + picked_ids, slots < K, other=0).to(tl.float32)
    out = row * K + slots
    tl.store(W + out, weights, slots < K)
    tl.store(I + out, picked_ids, slots < K)


def gemma4_fused_routing(gating_output, per_expert_scale, topk):
    t, e = gating_output.shape
    weights = gating_output.new_empty(t, topk, dtype=torch.float32)
    ids = gating_output.new_empty(t, topk, dtype=torch.int32)
    if t == 0 or topk == 0:
        return (weights, ids)
    log_e = (e - 1).bit_length()
    _kernel[(t,)](
        gating_output,
        per_expert_scale,
        weights,
        ids,
        gating_output.stride(0),
        gating_output.stride(1),
        e,
        1 << log_e,
        topk,
        1 << (topk - 1).bit_length(),
        log_e,
        num_warps=1,
        num_stages=1,
    )
    return (weights, ids)


__all__ = ["gemma4_fused_routing"]

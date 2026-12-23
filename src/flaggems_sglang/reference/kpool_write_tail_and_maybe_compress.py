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

"""Independent Torch baseline with the same in-place/None return contract."""

import torch


def reference(
    pool,
    buf,
    key,
    score,
    tail_k,
    tail_score,
    ape,
    req_pool_indices,
    write_start,
    tail_logical_start,
    write_loc,
    out_cache_loc,
    num_draft_tokens,
    round_scale,
    effective_n_per_batch=None,
):
    if key.shape[0] == 0:
        return
    n = num_draft_tokens
    size = pool.index_kpool
    bs = key.shape[0] // n
    page_size = pool.slots_per_page
    max_closed = (n + size - 1) // size
    active = out_cache_loc.reshape(bs, n)[:, 0] != 0
    req = req_pool_indices[active].long()
    start = write_start[active].long()
    base = tail_logical_start.reshape(bs, max_closed)[active].long()
    locs = write_loc.reshape(bs, max_closed)[active].long()
    gate = (
        n if effective_n_per_batch is None else effective_n_per_batch[active]
    )
    if effective_n_per_batch is not None:
        gate = gate.clamp(0, n)
    closed = (start + gate) // size - start // size
    keys = key.reshape(bs, n, 128)[active]
    scores = score.reshape(bs, n, 128)[active]
    for i in range(n):
        slot = (start + i) % tail_k.shape[1]
        tail_k[req, slot] = keys[:, i].to(tail_k.dtype)
        tail_score[req, slot] = scores[:, i].to(tail_score.dtype)

    slots = torch.arange(size, device=key.device)
    cols = torch.arange(128, device=key.device)
    flat = buf.view(-1)
    scales = buf.view(torch.float32).view(-1)
    for p in range(max_closed):
        selected = p < closed
        selected_req = req[selected]
        logical_base = base[selected, p]
        phys = (logical_base[:, None] + slots) % tail_k.shape[1]
        k = tail_k[selected_req[:, None], phys].float()
        s = tail_score[selected_req[:, None], phys].float() + ape.float()
        pooled = (k * torch.softmax(s, dim=1)).sum(dim=1)
        x = pooled.to(torch.bfloat16).float()
        # Normalized Sylvester Hadamard transform, independently in Torch.
        for stride in (1, 2, 4, 8, 16, 32, 64):
            pairs = x.reshape(x.shape[0], 128 // (2 * stride), 2, stride)
            a, b = pairs[:, :, 0], pairs[:, :, 1]
            x = torch.stack((a + b, a - b), dim=2).reshape(x.shape[0], 128)
        x = (x * (128**-0.5)).to(torch.bfloat16).float()
        qmax = 127.0
        scale = x.abs().amax(dim=1).clamp_min(1e-4) / qmax
        if round_scale:
            scale = torch.exp2(torch.ceil(torch.log2(scale)))
        q = (x / scale[:, None]).clamp(-qmax, qmax)
        q = torch.where(q >= 0, torch.floor(q + 0.5), torch.ceil(q - 0.5))
        q = q.to(torch.int8)
        loc = locs[selected, p]
        page, slot = loc // page_size, loc % page_size
        offset = slot[:, None] * 128 + cols
        flat[page[:, None] * buf.shape[1] + offset] = q.view(torch.uint8)
        scale_offset = page * (buf.shape[1] // 4) + page_size * 128 // 4 + slot
        scales[scale_offset] = scale

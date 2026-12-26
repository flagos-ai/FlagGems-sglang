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

"""Independent KDA recurrence and checkpoint reference."""

import torch


def step(alog, bias, q, k, v, a, beta, state, lower_bound):
    q, k, v, a, beta = (x.float() for x in (q, k, v, a, beta))
    q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * (128**-0.5)
    k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    decay = (lower_bound * (alog.exp()[:, None] * (a + bias)).sigmoid()).exp()
    state = state * decay.unsqueeze(-2)
    correction = (
        v - (state * k.unsqueeze(-2)).sum(-1)
    ) * beta.sigmoid().unsqueeze(-1)
    state = state + correction.unsqueeze(-1) * k.unsqueeze(-2)
    return (state * q.unsqueeze(-2)).sum(-1).bfloat16(), state


def reference(
    alog,
    bias,
    q,
    k,
    v,
    a,
    beta,
    source,
    src_ids,
    edges,
    scratch,
    dst_ids,
    lower_bound,
):
    out = torch.empty_like(q)
    boundaries = edges.tolist()
    for row, (src, dst) in enumerate(zip(src_ids.tolist(), dst_ids.tolist())):
        start, stop = boundaries[row : row + 2]
        if start == stop:
            continue
        state = source[src] if src >= 0 else torch.zeros_like(source[0])
        for i in range(start, stop):
            out[i], state = step(
                alog, bias, q[i], k[i], v[i], a[i], beta[i], state, lower_bound
            )
            if dst >= 0:
                scratch[dst, i - start].copy_(state)
    return out

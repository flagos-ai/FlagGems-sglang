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

"""Reference for the chunked gated delta-rule forward (vLLM-Ascend chunk.py).

Chunking is only a scheduling decision: the chunked and fused-recurrent forms
compute the same gated delta-rule recurrence, so the reference is the plain
sequential recurrence. For each head ``h`` and step ``t``::

    decay  = exp(g_t)
    pred   = decay * (S . k_t)              # S is [V, K]
    vcorr  = (v_t - pred) * beta_t
    S      = S * decay + outer(vcorr, k_t)
    o_t    = S . (q_t * scale)

Shapes: ``q, k`` are ``[B, T, H, K]``; ``v`` is ``[B, T, H, V]``; ``g`` and
``beta`` are ``[B, T, H]``. ``scale`` defaults to ``K ** -0.5``. With
``use_qk_l2norm_in_kernel`` the per-step ``q``/``k`` rows are L2-normalized
before the ``scale`` multiply. Returns ``(output, final_state)`` where
``final_state`` is ``None`` unless ``output_final_state`` is set.

This reference covers the single-sequence (``cu_seqlens is None``) path used by
the correctness and benchmark shapes. The (batch, head) axes are vectorized so
the sequential loop runs ``T`` steps instead of ``B * H * T``; this matters
because the benchmark times this reference as the baseline for shapes with
``T = 4096`` and 16 heads.
"""

import torch


def reference(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
):
    B, T, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    if use_qk_l2norm_in_kernel:
        qf = qf / qf.pow(2).sum(-1, keepdim=True).add(1e-6).sqrt()
        kf = kf / kf.pow(2).sum(-1, keepdim=True).add(1e-6).sqrt()

    # Batch the (b, h) axes into one tensor so every step is a single
    # vectorized op instead of B * H separate launches. This is purely a
    # scheduling change: each (b, h, t) element performs the same fp32
    # multiply, add and K-reduction in the same order as the per-head loop,
    # so the result is bit-identical.
    # S is kept as [B, H, V, K]; initial_state stores [B, H, K, V].
    if initial_state is None:
        S = torch.zeros(B, H, V, K, device=q.device, dtype=torch.float32)
    else:
        S = initial_state.float().transpose(-1, -2).contiguous()

    # Time-major views expose each step's [B, H, *] slice without a per-step
    # copy of the whole tensor.
    kT = kf.transpose(1, 2)  # [B, H, T, K]
    qT = qf.transpose(1, 2) * scale  # [B, H, T, K]
    vT = vf.transpose(1, 2)  # [B, H, T, V]
    gT = gf.transpose(1, 2)  # [B, H, T]
    bT = bf.transpose(1, 2)  # [B, H, T]
    out = torch.empty(B, H, T, V, device=q.device, dtype=torch.float32)

    for t in range(T):
        kt = kT[:, :, t]  # [B, H, K]
        qt = qT[:, :, t]  # [B, H, K]
        vt = vT[:, :, t]  # [B, H, V]
        decay = torch.exp(gT[:, :, t])  # [B, H]
        pred = decay.unsqueeze(-1) * (S * kt.unsqueeze(-2)).sum(-1)
        vcorr = (vt - pred) * bT[:, :, t].unsqueeze(-1)
        S = S * decay.unsqueeze(-1).unsqueeze(-1) + vcorr.unsqueeze(
            -1
        ) * kt.unsqueeze(-2)
        out[:, :, t] = (S * qt.unsqueeze(-2)).sum(-1)

    state = S.transpose(-1, -2).contiguous()
    final_state = state if output_final_state else None
    return out.transpose(1, 2).contiguous().to(v.dtype), final_state

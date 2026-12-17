# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from __future__ import annotations

import torch


def reference(
    router_logits: torch.Tensor,
    topk: int,
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    moe_softcapping: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = router_logits.float()
    if moe_softcapping > 0.0:
        logits = moe_softcapping * torch.tanh(logits / moe_softcapping)
    probs = torch.softmax(logits, dim=-1)
    scores = (
        probs if correction_bias is None else probs + correction_bias.float()
    )
    num_tokens = scores.shape[0]
    if num_tokens == 0:
        out_w = (
            torch.empty(
                (0, topk), dtype=torch.float32, device=router_logits.device
            )
            if topk_weights is None
            else topk_weights
        )
        out_ids = (
            torch.empty(
                (0, topk), dtype=torch.int32, device=router_logits.device
            )
            if topk_ids is None
            else topk_ids
        )
        return out_w, out_ids

    # Stable descending sort preserves lower-expert-ID tie-breaking.
    _, order = torch.sort(scores, dim=-1, descending=True, stable=True)
    selected = order[:, :topk]
    weights = probs.gather(-1, selected)
    if renormalize:
        weights = weights / torch.clamp(
            weights.sum(dim=-1, keepdim=True), min=1e-20
        )
    selected_i32 = selected.to(torch.int32)
    if topk_weights is not None:
        topk_weights.copy_(weights)
        weights = topk_weights
    if topk_ids is not None:
        topk_ids.copy_(selected_i32)
        selected_i32 = topk_ids
    return weights, selected_i32

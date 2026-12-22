# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch
import torch.nn.functional as F

from flaggems_sglang.ops.qwen4_moe_decode import (
    qwen4_moe_decode_g1_silu,
    qwen4_moe_decode_g2,
)
from flaggems_sglang.ops.qwen4_moe_prefill_g1_silu import (
    qwen4_moe_prefill_g1_silu,
    qwen4_moe_prefill_g1_silu_packed,
)
from flaggems_sglang.ops.qwen4_moe_unperm_sum import qwen4_moe_unperm_sum
from flaggems_sglang.runtime.backend._mthreads.lowering import (
    musa_lowering_options,
)

from . import conftest as cfg


def _reference_moe(x, w1, w2, topk_weights, topk_ids):
    x_f = x.float()
    w1_f = w1.float()
    w2_f = w2.float()
    out = torch.zeros_like(x_f)
    for tok in range(x.shape[0]):
        for k_idx in range(topk_ids.shape[1]):
            exp = int(topk_ids[tok, k_idx].item())
            gate_up = x_f[tok] @ w1_f[exp].t()
            gate, up = gate_up[:80], gate_up[80:]
            act = F.silu(gate) * up
            proj = act @ w2_f[exp].t()
            out[tok] += proj * float(topk_weights[tok, k_idx].item())
    return out.to(x.dtype)


@pytest.mark.parametrize("num_tokens", [0, 1, 37, 129])
@pytest.mark.parametrize("block_m", [64, 128])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_qwen4_moe_prefill_packed_and_unperm_sum(
    num_tokens, block_m, ids_dtype
):
    torch.manual_seed(17)
    num_experts, hidden, top_k = 16, 256, 4
    dev = cfg.device
    x = (
        torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    w1 = (
        torch.randn(
            (num_experts, 160, hidden), dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    w2 = (
        torch.randn(
            (num_experts, hidden, 80), dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    # Deliberately leave several experts with zero tokens.
    topk_ids = torch.randint(
        0, num_experts // 2, (num_tokens, top_k), dtype=ids_dtype, device=dev
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32, device=dev),
        dim=-1,
    )

    d1_act, inv_perm, counts = qwen4_moe_prefill_g1_silu_packed(
        x, w1, topk_ids, block_m=block_m
    )
    assert d1_act.shape == (num_tokens * top_k, 80)
    assert inv_perm.shape == (num_tokens * top_k,)
    assert counts.shape == (num_experts,)
    assert int(counts.sum().item()) == num_tokens * top_k

    if num_tokens == 0:
        out = qwen4_moe_unperm_sum(
            torch.empty((0, hidden), dtype=torch.bfloat16, device=dev),
            inv_perm,
            topk_weights,
        )
        assert out.shape == (0, hidden)
        return

    # Reference grouped down-projection on exact packed rows.
    d2_sorted = torch.empty(
        (num_tokens * top_k, hidden), dtype=torch.bfloat16, device=dev
    )
    offset = 0
    for exp_id in range(num_experts):
        cnt = int(counts[exp_id].item())
        if cnt > 0:
            d2_sorted[offset : offset + cnt] = (
                d1_act[offset : offset + cnt].float() @ w2[exp_id].float().t()
            ).to(torch.bfloat16)
            offset += cnt

    out_buf = torch.empty(
        (num_tokens, hidden), dtype=torch.bfloat16, device=dev
    )
    actual = qwen4_moe_unperm_sum(
        d2_sorted, inv_perm, topk_weights, out=out_buf
    )
    assert actual is out_buf
    ref = _reference_moe(x, w1, w2, topk_weights, topk_ids)
    torch.testing.assert_close(
        actual.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2
    )


def test_qwen4_moe_prefill_aligned_odd_length():
    torch.manual_seed(23)
    dev = cfg.device
    num_tokens, num_experts, hidden, top_k, align_m = 37, 8, 256, 4, 64
    x = (
        torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    w1 = (
        torch.randn(
            (num_experts, 160, hidden), dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=dev
    )

    # Build synthetic sorted_ids with non-multiple-of-align_m trailing padding
    # (matching SGLang's moe_align_block_size max_num_tokens_padded behavior).
    num_valid = num_tokens * top_k
    flat_ids = topk_ids.reshape(-1).cpu().tolist()
    by_exp = [[] for _ in range(num_experts)]
    for idx, eid in enumerate(flat_ids):
        by_exp[eid].append(idx)
    sorted_list = []
    expert_list = []
    for eid, rows in enumerate(by_exp):
        if not rows:
            continue
        padded = ((len(rows) + align_m - 1) // align_m) * align_m
        sorted_list.extend(rows)
        sorted_list.extend([num_valid] * (padded - len(rows)))
        expert_list.extend([eid] * (padded // align_m))
    ntp_val = len(sorted_list)
    extra = 19  # deliberate non-multiple of align_m
    sorted_ids = torch.tensor(
        sorted_list + [num_valid] * (align_m + extra),
        dtype=torch.int32,
        device=dev,
    )
    expert_ids = torch.tensor(expert_list + [0], dtype=torch.int32, device=dev)
    ntp = torch.tensor([ntp_val], dtype=torch.int32, device=dev)

    d1_act, inv_perm, m_indices = qwen4_moe_prefill_g1_silu(
        x, w1, sorted_ids, expert_ids, ntp, top_k, align_m=align_m
    )
    assert d1_act.shape[0] % align_m == 0
    assert d1_act.shape[0] >= ntp_val
    # Trailing padded rows past ntp_val must be cleanly zeroed.
    assert float(d1_act[ntp_val:].abs().max().item()) == 0.0
    assert int((m_indices[ntp_val:] == -1).all().item()) == 1


def test_musa_lowering_options_cpu_and_filtering():
    assert (
        musa_lowering_options(torch.device("cpu"), fp32_vector_width=4) == {}
    )
    filtered = musa_lowering_options(
        torch.device(cfg.device),
        definitely_nonexistent_flag=123,
    )
    assert "definitely_nonexistent_flag" not in filtered


@pytest.mark.parametrize("num_tokens", [0, 1, 16, 64])
def test_qwen4_moe_decode_g1_silu_and_g2(num_tokens):
    torch.manual_seed(31)
    dev = cfg.device
    num_experts, hidden, top_k, align_m = 16, 256, 4, 16
    x = (
        torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    w1 = (
        torch.randn(
            (num_experts, 160, hidden), dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    w2 = (
        torch.randn(
            (num_experts, hidden, 80), dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=dev
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32, device=dev),
        dim=-1,
    )

    num_valid = num_tokens * top_k
    flat_ids = topk_ids.reshape(-1).cpu().tolist()
    by_exp = [[] for _ in range(num_experts)]
    for idx, eid in enumerate(flat_ids):
        by_exp[eid].append(idx)
    sorted_list = []
    expert_list = []
    for eid, rows in enumerate(by_exp):
        if not rows:
            continue
        padded = ((len(rows) + align_m - 1) // align_m) * align_m
        sorted_list.extend(rows)
        sorted_list.extend([num_valid] * (padded - len(rows)))
        expert_list.extend([eid] * (padded // align_m))
    ntp_val = len(sorted_list)
    if ntp_val == 0:
        sorted_list = [0] * align_m
        expert_list = [0]
    sorted_ids = torch.tensor(sorted_list, dtype=torch.int32, device=dev)
    expert_ids = torch.tensor(expert_list, dtype=torch.int32, device=dev)
    ntp = torch.tensor([ntp_val], dtype=torch.int32, device=dev)

    c1_act = qwen4_moe_decode_g1_silu(
        x, w1, sorted_ids, expert_ids, ntp, top_k
    )
    c2_flat = qwen4_moe_decode_g2(
        c1_act, w2, topk_weights, sorted_ids, expert_ids, ntp
    )
    assert c1_act.shape == (num_valid, 80)
    assert c2_flat.shape == (num_valid, hidden)
    if num_tokens == 0:
        return
    actual = c2_flat.view(num_tokens, top_k, hidden).float().sum(dim=1)
    ref = _reference_moe(x, w1, w2, topk_weights, topk_ids).float()
    torch.testing.assert_close(actual, ref, atol=2.5e-2, rtol=2.5e-2)

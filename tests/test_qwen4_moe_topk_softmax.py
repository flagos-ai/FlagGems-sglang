# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

from flaggems_sglang.ops.qwen4_moe_topk_softmax import qwen4_moe_topk_softmax
from flaggems_sglang.reference import get_reference

from . import conftest as cfg


@pytest.mark.qwen4_moe_topk_softmax
@pytest.mark.parametrize("num_tokens", [0, 1, 16, 128, 1024])
@pytest.mark.parametrize("num_experts,topk", [(16, 2), (512, 10)])
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32]
)
@pytest.mark.parametrize("renormalize", [True, False])
def test_qwen4_moe_topk_softmax_basic(
    num_tokens, num_experts, topk, dtype, renormalize
):
    reference = get_reference("qwen4_moe_topk_softmax")
    gen = torch.Generator(device="cpu").manual_seed(42)
    # Use distinct scaled values to avoid borderline BF16 ties.
    logits = (
        torch.randn(
            (num_tokens, num_experts), generator=gen, dtype=torch.float32
        )
        * 3.0
    ).to(dtype=dtype, device=cfg.device)
    actual_w, actual_ids = qwen4_moe_topk_softmax(
        logits, topk, renormalize=renormalize
    )
    ref_w, ref_ids = reference(logits.cpu(), topk, renormalize=renormalize)
    torch.testing.assert_close(actual_ids.cpu(), ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(actual_w.cpu(), ref_w, atol=1e-4, rtol=1e-4)


@pytest.mark.qwen4_moe_topk_softmax
@pytest.mark.parametrize("bias_enabled", [False, True])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("softcap", [0.0, 10.0])
def test_qwen4_moe_topk_softmax_bias_and_softcap(
    bias_enabled, renormalize, softcap
):
    reference = get_reference("qwen4_moe_topk_softmax")
    gen = torch.Generator(device="cpu").manual_seed(7)
    # Padded slice exercises non-contiguous row stride on 1-D and 2-D kernels.
    logits_full = (
        torch.randn((80, 260), generator=gen, dtype=torch.float32) * 5.0
    ).to(dtype=torch.bfloat16, device=cfg.device)
    logits = logits_full[:70, :256]
    bias = (
        (torch.randn((256,), generator=gen, dtype=torch.float32) * 0.05).to(
            device=cfg.device
        )
        if bias_enabled
        else None
    )
    out_w = torch.empty((70, 8), dtype=torch.float32, device=cfg.device)
    out_ids = torch.empty((70, 8), dtype=torch.int32, device=cfg.device)
    actual_w, actual_ids = qwen4_moe_topk_softmax(
        logits,
        8,
        renormalize=renormalize,
        correction_bias=bias,
        moe_softcapping=softcap,
        topk_weights=out_w,
        topk_ids=out_ids,
    )
    assert actual_w is out_w
    assert actual_ids is out_ids
    ref_w, ref_ids = reference(
        logits.cpu(),
        8,
        renormalize=renormalize,
        correction_bias=bias.cpu() if bias is not None else None,
        moe_softcapping=softcap,
    )
    torch.testing.assert_close(actual_ids.cpu(), ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(actual_w.cpu(), ref_w, atol=1e-4, rtol=1e-4)


@pytest.mark.qwen4_moe_topk_softmax
def test_qwen4_moe_topk_softmax_tie_breaking():
    reference = get_reference("qwen4_moe_topk_softmax")
    logits = torch.zeros((4, 32), dtype=torch.bfloat16, device=cfg.device)
    logits[:, 5] = 2.0
    logits[:, 12] = 2.0
    logits[:, 3] = 2.0
    actual_w, actual_ids = qwen4_moe_topk_softmax(logits, 4, renormalize=True)
    ref_w, ref_ids = reference(logits.cpu(), 4, renormalize=True)
    torch.testing.assert_close(actual_ids.cpu(), ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(actual_w.cpu(), ref_w, atol=1e-5, rtol=1e-5)


@pytest.mark.qwen4_moe_topk_softmax
def test_qwen4_moe_topk_softmax_packed_bf16_edge_cases():
    reference = get_reference("qwen4_moe_topk_softmax")
    # Exercise the packed uint32 BF16 path (512 experts, topk=10) with ties,
    # signed zeros (-0.0 vs +0.0), and NaN values.
    logits = torch.full(
        (4, 512), -1.0, dtype=torch.bfloat16, device=cfg.device
    )
    logits[0, [100, 10, 250, 3]] = 1.5
    logits[1, [20, 5]] = torch.tensor(
        [-0.0, 0.0], dtype=torch.bfloat16, device=cfg.device
    )
    logits[2, 7] = float("nan")
    logits[2, [1, 2, 3]] = 4.0
    logits[3, :] = torch.linspace(
        -2.0, 2.0, 512, dtype=torch.bfloat16, device=cfg.device
    )
    actual_w, actual_ids = qwen4_moe_topk_softmax(logits, 10, renormalize=True)
    ref_w, ref_ids = reference(logits.cpu(), 10, renormalize=True)
    # Row 0, 1, 3 must match tie-breaking and weights exactly.
    for row in (0, 1, 3):
        torch.testing.assert_close(
            actual_ids[row].cpu(), ref_ids[row], atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual_w[row].cpu(), ref_w[row], atol=1e-4, rtol=1e-4
        )
    # Row 2: NaN at expert 7 must be selected first (matches torch.topk).
    assert int(actual_ids[2, 0].item()) == 7


@pytest.mark.qwen4_moe_topk_softmax
def test_qwen4_moe_topk_softmax_validation():
    with pytest.raises(ValueError, match="2-D accelerator tensor"):
        qwen4_moe_topk_softmax(torch.zeros((4, 8), device="cpu"), 2)
    valid = torch.zeros((4, 16), dtype=torch.bfloat16, device=cfg.device)
    with pytest.raises(ValueError, match="topk must be between"):
        qwen4_moe_topk_softmax(valid, 0)
    with pytest.raises(ValueError, match="topk must be between"):
        qwen4_moe_topk_softmax(valid, 17)
    with pytest.raises(ValueError, match="at most 1024 experts"):
        qwen4_moe_topk_softmax(
            torch.zeros((2, 1025), dtype=torch.bfloat16, device=cfg.device), 2
        )

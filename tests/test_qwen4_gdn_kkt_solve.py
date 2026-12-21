# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

from flaggems_sglang.ops.qwen4_gdn_kkt_solve import qwen4_gdn_kkt_solve

from . import conftest as cfg


def _reference_kkt_inverse(k, g, beta, cu_seqlens, BT=64):
    """Exact FP32 lower-triangular inverse (I + A_strict_lower)^(-1)."""
    _, T, Hg, K = k.shape
    H = g.shape[2]
    gqa = H // Hg
    k_f = k[0].cpu().float()
    g_f = g[0].cpu().float()
    beta_f = beta[0].cpu().float()
    out = torch.zeros((1, T, H, BT), dtype=torch.float32)
    cu = cu_seqlens.cpu().tolist()
    for seq_idx in range(len(cu) - 1):
        bos, eos = cu[seq_idx], cu[seq_idx + 1]
        for start in range(bos, eos, BT):
            end = min(start + BT, eos)
            L = end - start
            for h in range(H):
                kh = k_f[start:end, h // gqa, :]
                gh = g_f[start:end, h]
                bh = beta_f[start:end, h]
                gram = kh @ kh.t()
                diff = (gh[:, None] - gh[None, :]).clamp(max=0.0)
                a = gram * torch.exp(diff) * bh[:, None]
                a = torch.tril(a, diagonal=-1)
                lhs = torch.eye(L, dtype=torch.float32) + a
                inv = torch.linalg.solve_triangular(
                    lhs,
                    torch.eye(L, dtype=torch.float32),
                    upper=False,
                    unitriangular=True,
                )
                out[0, start:end, h, :L] = inv
    return out


def _make_chunk_indices(cu_seqlens, BT=64):
    pairs = []
    cu = cu_seqlens.tolist()
    for seq_idx in range(len(cu) - 1):
        n_chunks = (cu[seq_idx + 1] - cu[seq_idx] + BT - 1) // BT
        for c in range(n_chunks):
            pairs.append([seq_idx, c])
    return torch.tensor(pairs, dtype=torch.int32, device=cu_seqlens.device)


@pytest.mark.parametrize("seqlens", [[64], [128, 73, 19]])
@pytest.mark.parametrize("correlated", [False, True])
def test_qwen4_gdn_kkt_solve_accuracy(seqlens, correlated):
    torch.manual_seed(42)
    T = sum(seqlens)
    H, Hg, K, BT = 24, 8, 128, 64
    cu = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens), 0).tolist()),
        dtype=torch.int32,
        device=cfg.device,
    )
    chunk_indices = _make_chunk_indices(cu, BT)

    if correlated:
        base = torch.randn(
            (1, 1, Hg, K), dtype=torch.float32, device=cfg.device
        )
        k = base + 0.05 * torch.randn(
            (1, T, Hg, K), dtype=torch.float32, device=cfg.device
        )
        k = (k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(
            torch.bfloat16
        )
        beta = torch.full(
            (1, T, H), 2.0, dtype=torch.bfloat16, device=cfg.device
        )
    else:
        k = torch.randn((1, T, Hg, K), dtype=torch.float32, device=cfg.device)
        k = (k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(
            torch.bfloat16
        )
        beta = torch.sigmoid(
            torch.randn((1, T, H), dtype=torch.float32, device=cfg.device)
        ).to(torch.bfloat16)

    # Monotonically decreasing per-token cumulative log decay per chunk.
    step_g = (
        -torch.rand((1, T, H), dtype=torch.float32, device=cfg.device) * 0.2
    )
    g = torch.zeros_like(step_g)
    for seq_idx in range(len(seqlens)):
        bos, eos = int(cu[seq_idx]), int(cu[seq_idx + 1])
        for start in range(bos, eos, BT):
            end = min(start + BT, eos)
            g[0, start:end] = torch.cumsum(step_g[0, start:end], dim=0)

    a_out = torch.empty((1, T, H, BT), dtype=torch.bfloat16, device=cfg.device)
    qwen4_gdn_kkt_solve(
        k, g, beta, a_out, cu, chunk_indices, T, H, Hg, K, BT=BT
    )
    ref = _reference_kkt_inverse(k, g, beta, cu, BT=BT)
    # Check active lower-triangular entries within each chunk.
    for seq_idx in range(len(seqlens)):
        bos, eos = int(cu[seq_idx]), int(cu[seq_idx + 1])
        for start in range(bos, eos, BT):
            end = min(start + BT, eos)
            L = end - start
            actual_blk = a_out[0, start:end, :, :L].cpu().float()
            ref_blk = ref[0, start:end, :, :L]
            torch.testing.assert_close(
                actual_blk, ref_blk, atol=2.5e-2, rtol=2.5e-2
            )


def test_qwen4_gdn_kkt_solve_validation():
    dev = cfg.device
    k = torch.zeros((1, 64, 8, 128), dtype=torch.bfloat16, device=dev)
    g = torch.zeros((1, 64, 24), dtype=torch.float32, device=dev)
    beta = torch.zeros((1, 64, 24), dtype=torch.bfloat16, device=dev)
    a_out = torch.zeros((1, 64, 24, 64), dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    ci = torch.tensor([[0, 0]], dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="BT=64"):
        qwen4_gdn_kkt_solve(k, g, beta, a_out, cu, ci, 64, 24, 8, 128, BT=32)

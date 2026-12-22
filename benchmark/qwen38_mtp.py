# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Run with python -m benchmark.qwen38_mtp on a free device."""

import json
from statistics import median

import torch

import flaggems_sglang as gems


def cases(device):
    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    for n in (16, 1024, 16384):
        yield "qwen4_hc_inject_combine", (
            rand(n, 4),
            rand(n, 2560),
            rand(n, 10240),
            4,
        )
        yield "moe_sum_reduce", (rand(n, 8, 2560), 0.5)
        yield "qwen4_moe_topk_softmax", (rand(n, 512), 8)
    for rows, width in ((16, 16384), (1024, 4096), (1024, 16384)):
        start = torch.zeros(rows, device=device, dtype=torch.int32)
        yield "qwen4_qsa_topk", (
            rand(rows, width),
            start,
            start + width,
            512,
            True,
        )
    # GDN KKT solve (BT=64, H=24, Hg=8, K=128)
    t_gdn = 4096
    cu = torch.tensor([0, t_gdn], device=device, dtype=torch.int32)
    ci = torch.stack(
        [
            torch.zeros(t_gdn // 64, device=device, dtype=torch.int32),
            torch.arange(t_gdn // 64, device=device, dtype=torch.int32),
        ],
        dim=1,
    )
    yield "qwen4_gdn_kkt_solve", (
        rand(1, t_gdn, 8, 128),
        torch.zeros((1, t_gdn, 24), device=device, dtype=torch.float32),
        torch.full((1, t_gdn, 24), 0.5, device=device, dtype=torch.bfloat16),
        torch.empty((1, t_gdn, 24, 64), device=device, dtype=torch.bfloat16),
        cu,
        ci,
        t_gdn,
        24,
        8,
        128,
    )
    # Zero-padding packed Prefill MoE gate/up + SiLU and unpermute-sum
    m_moe, e_moe, k_moe = 4096, 512, 10
    topk_ids = torch.randint(
        0, e_moe, (m_moe, k_moe), device=device, dtype=torch.int32
    )
    yield "qwen4_moe_prefill_g1_silu_packed", (
        rand(m_moe, 2560),
        rand(e_moe, 160, 2560),
        topk_ids,
    )
    inv_perm = torch.arange(m_moe * k_moe, device=device, dtype=torch.int32)
    topk_w = torch.full(
        (m_moe, k_moe), 0.1, device=device, dtype=torch.float32
    )
    yield "qwen4_moe_unperm_sum", (
        rand(m_moe * k_moe, 2560),
        inv_perm,
        topk_w,
    )
    # Decode Split-K HC down+inject + scale-SiLU (M=16, 64)
    for m_hc in (16, 64):
        yield "qwen4_hc_down_inject_silu", (
            rand(m_hc, 10240),
            rand(132, 10240),
            128,
            4,
        )
    # Decode fused MoE G1+SiLU and G2 (M=256, E=512, K=10)
    m_dec = 256
    sorted_ids = torch.arange(m_dec * k_moe, device=device, dtype=torch.int32)
    n_blks = (m_dec * k_moe + 15) // 16
    expert_ids = torch.arange(n_blks, device=device, dtype=torch.int32) % e_moe
    ntp = torch.tensor(m_dec * k_moe, device=device, dtype=torch.int32)
    yield "qwen4_moe_decode_g1_silu", (
        rand(m_dec, 2560),
        rand(e_moe, 160, 2560),
        sorted_ids,
        expert_ids,
        ntp,
        k_moe,
    )
    yield "qwen4_moe_decode_g2", (
        rand(m_dec * k_moe, 80),
        rand(e_moe, 2560, 80),
        torch.full((m_dec, k_moe), 0.1, device=device, dtype=torch.float32),
        sorted_ids,
        expert_ids,
        ntp,
    )


def main():
    torch.manual_seed(42)
    device = torch.get_device_module(gems.device)
    for name, args in cases(gems.device):
        fn = gems.get_op(name)
        if fn is None:
            raise RuntimeError(f"missing operator {name}")
        for _ in range(4):
            fn(*args)
        device.synchronize()
        samples = []
        for _ in range(9):
            start = device.Event(enable_timing=True)
            end = device.Event(enable_timing=True)
            start.record()
            for _ in range(8):
                fn(*args)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 8)
        print(
            json.dumps(
                dict(
                    op=name,
                    shape=list(args[0].shape),
                    impl=fn.__module__,
                    median_us=median(samples),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

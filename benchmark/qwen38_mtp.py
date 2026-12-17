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

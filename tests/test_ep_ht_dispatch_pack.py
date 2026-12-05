# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flaggems_sglang import get_op


def check_packets(pack, rows, hidden, topk, tme):
    peers, experts_per_rank = 8, 36
    experts = peers * experts_per_rank
    group = hidden // 128
    activation_offset = 128 + ((group * 4 + 127) // 128) * 128
    record_size = activation_offset + hidden
    generator = torch.Generator(device="cpu").manual_seed(901)
    x = torch.randint(
        0, 256, (rows, hidden), dtype=torch.uint8, generator=generator
    )
    scales = torch.rand((rows, group), generator=generator)
    weights = torch.rand((rows, topk), generator=generator)
    ids = torch.randint(0, experts, (rows, topk), generator=generator)
    placement = torch.arange(experts, dtype=torch.int32).roll(13)
    if rows > 2:
        ids[0].fill_(-1)
        ids[1].fill_(experts)
        ids[2].fill_(16)
        placement[16] = -1

    device = "musa"
    packets = torch.empty(
        (peers, rows, record_size), device=device, dtype=torch.uint8
    )
    counts = torch.empty(peers, device=device, dtype=torch.int32)
    slots = torch.empty((peers, rows), device=device, dtype=torch.int32)
    masks = torch.empty_like(slots)
    operands = (x, scales, ids, weights, placement)
    pack(
        *(arg.to(device) for arg in operands),
        packets,
        counts,
        slots,
        masks,
        experts_per_rank=experts_per_rank,
        use_tme=tme,
    )
    mapping = torch.full(ids.shape, -1, dtype=torch.int32)
    valid = (ids >= 0) & (ids < experts)
    mapping[valid] = placement[ids[valid]]
    cpu_counts = counts.cpu()
    cpu_packets = packets.cpu()
    for peer in range(peers):
        expected_rows = [
            row
            for row in range(rows)
            if any(
                peer * experts_per_rank
                <= expert
                < (peer + 1) * experts_per_rank
                for expert in mapping[row].tolist()
            )
        ]
        assert len(expected_rows) == cpu_counts[peer]
        for packet, row in zip(cpu_packets[peer], expected_rows):
            fields = packet[:72].view(torch.int32)
            mask = sum(
                1 << slot
                for slot, expert in enumerate(mapping[row].tolist())
                if peer * experts_per_rank
                <= expert
                < (peer + 1) * experts_per_rank
            )
            assert fields[0] == row
            assert fields[1] == mask
            assert torch.equal(fields[2 : 2 + topk], mapping[row])
            assert torch.equal(
                fields[10 : 10 + topk], ids[row].to(torch.int32)
            )
            assert torch.equal(
                packet[72 : 72 + 4 * topk].view(torch.float32), weights[row]
            )
            assert torch.equal(
                packet[128 : 128 + 4 * group].view(torch.float32), scales[row]
            )
            assert torch.equal(packet[activation_offset:], x[row])


@pytest.mark.parametrize(
    "rows,hidden,topk,tme",
    [
        (0, 4096, 8, False),
        (13, 2048, 4, False),
        (128, 4096, 8, True),
        (129, 7168, 8, True),
    ],
)
def test_dispatch_packetization(rows, hidden, topk, tme):
    pack = get_op("ep_ht_dispatch_pack")
    if (
        pack is None
        or not hasattr(torch, "musa")
        or not torch.musa.is_available()
    ):
        pytest.skip("MUSA expert dispatch packing is unavailable")
    check_packets(pack, rows, hidden, topk, tme)

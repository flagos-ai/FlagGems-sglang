# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MUSA peer-deduplicated high-throughput expert packetization."""

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    tle = None

__all__ = ["ep_ht_dispatch_pack"]


@triton.jit
def _dispatch_slots(
    Ids,
    Placement,
    Slots,
    Masks,
    Counts,
    S: tl.constexpr,
    B: tl.constexpr,
    K_TOP: tl.constexpr,
    K_EXPERTS_PER_RANK: tl.constexpr,
    E: tl.constexpr,
    P: tl.constexpr,
):
    peer = tl.program_id(0)
    row = tl.arange(0, B)
    bits = tl.full((B,), 0, tl.int32)
    for slot in tl.static_range(K_TOP):
        logical = tl.load(Ids + row * K_TOP + slot, row < S, -1)
        physical = tl.load(
            Placement + logical, (logical >= 0) & (logical < E), -1
        )
        bits = bits | tl.where(
            (physical >= 0)
            & (physical < P * K_EXPERTS_PER_RANK)
            & (physical // K_EXPERTS_PER_RANK == peer),
            1 << slot,
            0,
        )
    live = (row < S) & (bits != 0)
    offset = tl.cumsum(live.to(tl.int32), axis=0) - 1
    tl.store(Slots + peer * S + row, tl.where(live, offset, -1), row < S)
    tl.store(Masks + peer * S + row, bits, row < S)
    tl.store(Counts + peer, tl.sum(live.to(tl.int32), axis=0))


@triton.jit
def _dispatch_headers(
    Ids,
    Placement,
    Scale,
    Probability,
    Slots,
    Masks,
    Tx,
    S: tl.constexpr,
    K_TOP: tl.constexpr,
    E: tl.constexpr,
    K_SCALE_COUNT: tl.constexpr,
    K_DISPATCH_BYTES: tl.constexpr,
):
    peer = tl.program_id(0)
    row = tl.program_id(1)
    p = tl.load(Slots + peer * S + row)
    if p >= 0:
        bits = tl.load(Masks + peer * S + row)
        record = Tx + (peer * S + p) * K_DISPATCH_BYTES
        ints = record.to(tl.pointer_type(tl.int32))
        slot = tl.arange(0, 8)
        logical = tl.load(Ids + row * K_TOP + slot, slot < K_TOP, -1)
        physical = tl.load(
            Placement + logical, (logical >= 0) & (logical < E), -1
        )
        tl.store(ints, row)
        tl.store(ints + 1, bits)
        tl.store(ints + 2 + slot, physical)
        tl.store(ints + 10 + slot, logical)
        w = tl.load(Probability + row * K_TOP + slot, slot < K_TOP, 0)
        tl.store((record + 72).to(tl.pointer_type(tl.float32)) + slot, w)
        sid = tl.arange(0, 64)
        scale = tl.load(
            Scale + row * K_SCALE_COUNT + sid, sid < K_SCALE_COUNT, 0
        )
        tl.store(
            (record + 128).to(tl.pointer_type(tl.float32)) + sid,
            scale,
            sid < K_SCALE_COUNT,
        )


@triton.jit
def _plan_packet_headers(
    Ids,
    Placement,
    Scale,
    Probability,
    Slots,
    Counts,
    Tx,
    S: tl.constexpr,
    B: tl.constexpr,
    K_TOP: tl.constexpr,
    K_EXPERTS_PER_RANK: tl.constexpr,
    E: tl.constexpr,
    P: tl.constexpr,
    K_SCALE_COUNT: tl.constexpr,
    K_DISPATCH_BYTES: tl.constexpr,
):
    peer = tl.program_id(0)
    row = tl.arange(0, B)
    slot = tl.arange(0, 8)
    route = row[:, None] * K_TOP + slot[None, :]
    logical = tl.load(
        Ids + route, (row[:, None] < S) & (slot[None, :] < K_TOP), -1
    )
    physical = tl.load(Placement + logical, (logical >= 0) & (logical < E), -1)
    owned = (
        (physical >= 0)
        & (physical < P * K_EXPERTS_PER_RANK)
        & (physical // K_EXPERTS_PER_RANK == peer)
    )
    bits = tl.sum(tl.where(owned, 1 << slot[None, :], 0), axis=1)
    active = bits != 0
    packet = tl.cumsum(active.to(tl.int32), axis=0) - 1
    tl.store(Slots + peer * S + row, tl.where(active, packet, -1), row < S)
    tl.store(Counts + peer, tl.sum(active.to(tl.int32), axis=0))

    base = Tx + (peer * S + packet) * K_DISPATCH_BYTES
    meta = base.to(tl.pointer_type(tl.int32))
    tl.store(meta, row, active)
    tl.store(meta + 1, bits, active)
    tl.store(meta[:, None] + 2 + slot[None, :], physical, active[:, None])
    tl.store(meta[:, None] + 10 + slot[None, :], logical, active[:, None])
    weight = tl.load(
        Probability + route, (row[:, None] < S) & (slot[None, :] < K_TOP), 0
    )
    tl.store(
        (base + 72).to(tl.pointer_type(tl.float32))[:, None] + slot[None, :],
        weight,
        active[:, None],
    )
    group = tl.arange(0, 64)
    valid_group = active[:, None] & (group[None, :] < K_SCALE_COUNT)
    scale = tl.load(
        Scale + row[:, None] * K_SCALE_COUNT + group[None, :], valid_group, 0
    )
    tl.store(
        (base + 128).to(tl.pointer_type(tl.float32))[:, None] + group[None, :],
        scale,
        valid_group,
    )


@triton.jit
def _dispatch_payload(
    X,
    XD,
    Slots,
    Tx,
    S: tl.constexpr,
    USE_TLE: tl.constexpr,
    K_HIDDEN: tl.constexpr,
    K_DATA_OFF: tl.constexpr,
    K_DISPATCH_BYTES: tl.constexpr,
    K_TILE: tl.constexpr,
):
    peer = tl.program_id(0)
    row = tl.program_id(1)
    block = tl.program_id(2) * K_TILE
    p = tl.load(Slots + peer * S + row)
    if USE_TLE:
        stage = tle.gpu.alloc((1, K_TILE), tl.uint8)
        arrived = tle.gpu.alloc_barrier(expect_bytes=K_TILE)
    if p >= 0:
        start = Tx + (peer * S + p) * K_DISPATCH_BYTES + K_DATA_OFF + block
        lane = tl.arange(0, K_TILE)
        if USE_TLE:
            tle.gpu.copy(XD, stage, (1, K_TILE), (row, block), barrier=arrived)
            tle.gpu.barrier_wait(arrived, phaseIdx=0)
            data = tl.load(tle.gpu.local_ptr(stage))
            tl.store(start + lane[None, :], data)
        else:
            tl.store(start + lane, tl.load(X + row * K_HIDDEN + block + lane))


def _launch_ep_ht_dispatch_pack(
    activation,
    scale,
    expert_ids,
    weights,
    placement,
    packets,
    counts,
    slots,
    masks,
    *,
    experts_per_rank,
    descriptor=None,
):
    if activation.ndim != 2 or expert_ids.ndim != 2:
        raise ValueError("Activation and expert IDs must have rank two")
    rows, hidden = activation.shape
    peers = counts.numel()
    topk = expert_ids.shape[1]
    groups = hidden // 128
    data_off = 128 + triton.cdiv(groups * 4, 128) * 128
    record = data_off + hidden
    if (
        activation.device.type != "musa"
        or activation.dtype != torch.uint8
        or not 0 < hidden <= 8192
        or hidden % 512
        or not 0 < topk <= 8
        or not 0 < peers
        or experts_per_rank <= 0
        or placement.ndim != 1
        or placement.numel() == 0
        or placement.dtype not in (torch.int32, torch.int64)
        or expert_ids.dtype not in (torch.int32, torch.int64)
        or expert_ids.shape != (rows, topk)
        or scale.dtype != torch.float32
        or scale.shape != (rows, groups)
        or weights.dtype != torch.float32
        or weights.shape != (rows, topk)
        or packets.dtype != torch.uint8
        or packets.shape != (peers, rows, record)
        or counts.dtype != torch.int32
        or counts.shape != (peers,)
        or slots.dtype != torch.int32
        or slots.shape != (peers, rows)
        or masks.dtype != torch.int32
        or masks.shape != slots.shape
    ):
        raise ValueError("Unsupported expert dispatch packet geometry")
    operands = (
        activation,
        scale,
        expert_ids,
        weights,
        placement,
        packets,
        counts,
        slots,
        masks,
    )
    if any(
        t.device != activation.device or not t.is_contiguous()
        for t in operands
    ):
        raise ValueError(
            "Expert dispatch buffers must be contiguous on one MUSA device"
        )
    if rows == 0:
        counts.zero_()
        return None
    block = triton.next_power_of_2(rows)
    logical_experts = placement.numel()
    if rows <= 128:
        _plan_packet_headers[(peers,)](
            expert_ids,
            placement,
            scale,
            weights,
            slots,
            counts,
            packets,
            rows,
            block,
            topk,
            experts_per_rank,
            logical_experts,
            peers,
            groups,
            record,
            num_warps=4,
        )
    else:
        _dispatch_slots[(peers,)](
            expert_ids,
            placement,
            slots,
            masks,
            counts,
            rows,
            block,
            topk,
            experts_per_rank,
            logical_experts,
            peers,
            num_warps=4,
        )
        _dispatch_headers[(peers, rows)](
            expert_ids,
            placement,
            scale,
            weights,
            slots,
            masks,
            packets,
            rows,
            topk,
            logical_experts,
            groups,
            record,
            num_warps=4,
        )
    return _dispatch_payload[(peers, rows, hidden // 512)](
        activation,
        descriptor,
        slots,
        packets,
        rows,
        descriptor is not None,
        hidden,
        data_off,
        record,
        512,
        num_warps=4,
    )


def ep_ht_dispatch_pack(
    activation,
    scale,
    expert_ids,
    weights,
    placement,
    packets,
    counts,
    slots,
    masks,
    *,
    experts_per_rank,
    use_tme=True,
):
    """Pack one record per source token and destination peer.

    Activation is contiguous FP8 bytes. Scale holds one FP32 value per 128
    values. Expert IDs and placement are signed and negative IDs are inactive.
    The first 128 bytes of each wire record hold the original row, a slot
    mask, eight physical IDs, eight logical IDs and eight FP32 weights.
    The scales start at byte 128 and the activation follows their aligned
    span. Only records below the per-peer counts are initialized.

    Packet buffers and the two int32 routing workspaces are caller-owned.
    This operation uses the caller's current stream.
    """
    descriptor = None
    if (
        use_tme
        and tle is not None
        and activation.device.type == "musa"
        and activation.ndim == 2
        and activation.shape[0] > 0
        and activation.is_contiguous()
        and activation.shape[1] % 512 == 0
        and activation.shape[1] > 0
    ):
        descriptor = TensorDescriptor.from_tensor(activation, [1, 512])
    _launch_ep_ht_dispatch_pack(
        activation,
        scale,
        expert_ids,
        weights,
        placement,
        packets,
        counts,
        slots,
        masks,
        experts_per_rank=experts_per_rank,
        descriptor=descriptor,
    )

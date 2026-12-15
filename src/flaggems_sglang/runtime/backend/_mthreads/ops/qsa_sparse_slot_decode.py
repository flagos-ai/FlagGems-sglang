# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import torch
import triton
import triton.language as tl


@triton.jit
def _scores(
    Q,
    K,
    SLOTS,
    COUNT,
    BUF,
    M,
    NORMALIZERS,
    SCALE,
    SQ: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
    SKH: tl.constexpr,
    SI: tl.constexpr,
    PAGES: tl.constexpr,
    W: tl.constexpr,
    NT: tl.constexpr,
    HG: tl.constexpr,
    HF_LOGIT: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    group = tl.program_id(2)
    row_group = row * HG + group
    head = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    col = tl.arange(0, 64)
    count = tl.load(COUNT + row)
    if tile * 64 >= count:
        return
    pos = tile * 64 + col
    i = tl.load(SLOTS + row * SI + pos, (pos < W) & (pos < count), -1).to(
        tl.int64
    )
    qaddr = Q + row * SQ + (group * 8 + head[:, None]) * SH + dim[None, :]
    kaddr = K + i[:, None] * SK + group * SKH + dim[None, :]
    valid_head = (head < 8)[:, None]
    valid_key = ((i >= 0) & (i < PAGES))[:, None]
    q0 = tl.load(qaddr, valid_head, 0.0)
    k0 = tl.load(kaddr, valid_key, 0.0).to(tl.bfloat16)
    acc = tl.dot(k0, tl.trans(q0))
    q1 = tl.load(qaddr + 128, valid_head, 0.0)
    k1 = tl.load(kaddr + 128, valid_key, 0.0).to(tl.bfloat16)
    score = tl.trans(tl.dot(k1, tl.trans(q1), acc))
    if HF_LOGIT:
        score = score.to(tl.bfloat16).to(tl.float32)
    logits = tl.where(
        ((i >= 0) & (i < PAGES))[None, :],
        score * (SCALE * 1.4426950408889634),
        -float("inf"),
    )
    mx = tl.max(logits, 1)
    safe = tl.where(mx == -float("inf"), 0.0, mx)
    den = tl.sum(tl.exp2(logits - safe[:, None]), 1)
    tl.store(
        BUF
        + ((row_group * NT + tile) * 8 + head[:, None]) * 64
        + col[None, :],
        logits,
        (head < 8)[:, None],
    )
    tl.store(M + (row_group * NT + tile) * 8 + head, mx, head < 8)
    tl.store(NORMALIZERS + (row_group * NT + tile) * 8 + head, den, head < 8)


@triton.jit
def _product(
    V,
    SLOTS,
    COUNT,
    BUF,
    M,
    NORMALIZERS,
    OUT,
    SI: tl.constexpr,
    SV: tl.constexpr,
    SVH: tl.constexpr,
    SO: tl.constexpr,
    OH: tl.constexpr,
    PAGES: tl.constexpr,
    W: tl.constexpr,
    NT: tl.constexpr,
    EXT: tl.constexpr,
    FD: tl.constexpr,
    SPLIT: tl.constexpr,
    PER: tl.constexpr,
    HG: tl.constexpr,
):
    row = tl.program_id(1)
    chunk = tl.program_id(0)
    group, part = tl.program_id(2) // SPLIT, tl.program_id(2) % SPLIT
    row_group = row * HG + group
    head = tl.arange(0, 16)
    dim = chunk * FD + tl.arange(0, FD)
    col = tl.arange(0, 64)
    ntiles = tl.cdiv(tl.minimum(W, tl.load(COUNT + row)), 64)
    t = tl.arange(0, EXT)
    pos = (row_group * NT + t[:, None]) * 8 + head[None, :]
    mask = (t < ntiles)[:, None] & (head < 8)[None, :]
    mx = tl.load(M + pos, mask, -float("inf"))
    den = tl.load(NORMALIZERS + pos, mask, 0.0)
    peak = tl.max(mx, 0)
    safe = tl.where(peak == -float("inf"), 0.0, peak)
    total = tl.sum(den * tl.exp2(mx - safe[None, :]), 0)
    inv = tl.where(total > 0.0, 1.0 / total, 0.0)
    acc = tl.full((16, FD), 0.0, tl.float32)
    for tile in range(part * PER, tl.minimum((part + 1) * PER, ntiles)):
        col_id = tile * 64 + col
        i = tl.load(
            SLOTS + row * SI + col_id,
            (col_id < W) & (col_id < tl.load(COUNT + row)),
            -1,
        ).to(tl.int64)
        logits = tl.load(
            BUF
            + ((row_group * NT + tile) * 8 + head[:, None]) * 64
            + col[None, :],
            (head < 8)[:, None],
            -float("inf"),
        )
        value = tl.load(
            V + i[:, None] * SV + group * SVH + dim[None, :],
            ((i >= 0) & (i < PAGES))[:, None],
            0.0,
        ).to(tl.bfloat16)
        probability = (tl.exp2(logits - safe[:, None]) * inv[:, None]).to(
            tl.bfloat16
        )
        acc = tl.dot(probability, value, acc)
    tl.store(
        OUT
        + (row_group * SPLIT + part) * SO
        + head[:, None] * OH
        + dim[None, :],
        acc,
        (head < 8)[:, None],
    )


@triton.jit
def _merge(
    P,
    OUT,
    SO: tl.constexpr,
    OH: tl.constexpr,
    PARTS: tl.constexpr,
    ST: tl.constexpr,
    HG: tl.constexpr,
):
    row_group = tl.program_id(0)
    tile = tl.program_id(1)
    row, group = row_group // HG, row_group % HG
    p = tl.arange(0, ST)
    d = tile * 256 + tl.arange(0, 256)
    x = tl.load(
        P + (row_group * PARTS + p[:, None]) * 2048 + d[None, :],
        (p < PARTS)[:, None],
        0.0,
    )
    y = tl.sum(x, 0)
    tl.store(OUT + row * SO + (group * 8 + d // 256) * OH + (d % 256), y)


def qsa_sparse_slot_decode(
    q, k, v, slots, cnt, scale=0.0625, *, round_logits=False
):
    """Attend to physical token slots. Counts and slot IDs may change on
    graph replay.
    """
    if (
        q.ndim != 3
        or k.ndim != 3
        or k.shape != v.shape
        or k.shape[-1] != 256
        or q.shape[1:] != (8 * k.shape[1], 256)
        or k.shape[1] == 0
        or slots.ndim != 2
        or slots.shape[0] != q.shape[0]
        or slots.shape[1] == 0
        or cnt.shape != (q.shape[0],)
        or q.device.type != "musa"
        or any(t.device != q.device for t in (k, v, slots, cnt))
        or any(t.dtype != torch.bfloat16 for t in (q, k, v))
        or any(t.dtype != torch.int32 for t in (cnt, slots))
        or any(t.stride(-1) != 1 for t in (q, k, v, slots, cnt))
    ):
        raise ValueError(
            "expected BF16 Q/K/V, eight query heads per KV head, int32 "
            "physical slots and counts"
        )
    out = torch.empty_like(q)
    if not q.shape[0]:
        return out
    n, h, d = q.shape
    partials = 4
    groups = k.shape[1]
    w = slots.shape[1]
    nt = triton.cdiv(w, 64)
    fd = 64
    opt = dict(device=q.device, dtype=torch.float32)
    logits = torch.empty((n * groups, nt, 8, 64), **opt)
    maxima = torch.empty((n * groups, nt, 8), **opt)
    den = torch.empty_like(maxima)
    _scores[(n, nt, groups)](
        q,
        k,
        slots,
        cnt,
        logits,
        maxima,
        den,
        scale,
        *q.stride()[:2],
        *k.stride()[:2],
        slots.stride(0),
        k.shape[0],
        w,
        nt,
        groups,
        round_logits,
        num_warps=4,
        num_stages=1,
    )
    work = torch.empty((n * groups, partials, 8, 256), **opt)
    _product[(256 // fd, n, groups * partials)](
        v,
        slots,
        cnt,
        logits,
        maxima,
        den,
        work,
        slots.stride(0),
        *v.stride()[:2],
        work.stride(1),
        work.stride(2),
        v.shape[0],
        w,
        nt,
        triton.next_power_of_2(nt),
        fd,
        partials,
        triton.cdiv(nt, partials),
        groups,
        num_warps=4,
        num_stages=1,
    )
    _merge[(n * groups, 8)](
        work,
        out,
        *out.stride()[:2],
        partials,
        triton.next_power_of_2(partials),
        groups,
        num_warps=4,
    )

    return out


__all__ = ["qsa_sparse_slot_decode"]

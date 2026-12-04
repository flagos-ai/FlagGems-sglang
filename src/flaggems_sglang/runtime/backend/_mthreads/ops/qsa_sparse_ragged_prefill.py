# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import torch
import triton
import triton.language as tl


@triton.jit
def _head_p(
    Q,
    K,
    V,
    ZERO,
    INDICES,
    CU,
    OUT,
    SCALE,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SKT: tl.constexpr,
    SVT: tl.constexpr,
    SI: tl.constexpr,
    SO0: tl.constexpr,
    SO1: tl.constexpr,
    WIDTH: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    GQ: tl.constexpr,
    KV: tl.constexpr,
    KGH: tl.constexpr,
    VGH: tl.constexpr,
    BAD=None,
    RG: tl.constexpr = 0,
):
    row_rel = tl.program_id(0)
    ng = tl.program_id(1)
    batch = ng // KV
    group = ng % KV
    Q += group * GQ * SQ1
    OUT += group * GQ * SO1
    K += group * KGH
    V += group * VGH
    base = tl.load(CU + batch).to(tl.int64)
    end = tl.load(CU + batch + 1)
    row = base + row_rel
    if row >= end:
        return
    if RG:
        if tl.load(BAD + base // RG + batch + row_rel // RG) == 0:
            return
    d = tl.arange(0, 256)
    h = tl.arange(0, BH)
    lane = tl.arange(0, BN)
    query = tl.load(
        Q + row * SQ0 + h[:, None] * SQ1 + d[None, :], h[:, None] < GQ, 0.0
    )
    m = tl.full((BH,), -1e20, tl.float32)
    normalizer = tl.full((BH,), 0.0, tl.float32)
    acc = tl.full((256, BH), 0.0, tl.float32)
    for start in range(0, WIDTH, BN):
        col = start + lane
        t = tl.load(INDICES + row * SI + col, col < WIDTH, -1)
        valid = (t >= 0) & (t <= row_rel) & (t < end - base)
        ko = (base + tl.maximum(t, 0)) * SKT
        vo = (base + tl.maximum(t, 0)) * SVT
        key_row = tl.where(valid, K + ko, ZERO)
        keys = tl.load(key_row[:, None] + d[None, :])
        scores = tl.dot(keys, tl.trans(query)) * (SCALE * 1.4426950408889634)
        scores = tl.where(valid[:, None], scores, -1e20)
        mx = tl.maximum(m, tl.max(scores, 0))
        a = tl.exp2(m - mx)
        p = tl.where(valid[:, None], tl.exp2(scores - mx[None, :]), 0.0)
        value_row = tl.where(valid, V + vo, ZERO)
        values = tl.load(value_row[:, None] + d[None, :])
        acc = tl.dot(tl.trans(values), p.to(tl.bfloat16), acc * a[None, :])
        normalizer = normalizer * a + tl.sum(p, 0)
        m = mx
    output = tl.trans(acc / tl.maximum(normalizer, 1e-20)[None, :])
    tl.store(
        OUT + row * SO0 + h[:, None] * SO1 + d[None, :],
        output,
        h[:, None] < GQ,
    )


@triton.jit
def _count(
    INDICES,
    CU,
    F,
    BAD,
    NB: tl.constexpr,
    W: tl.constexpr,
    SI: tl.constexpr,
    RG: tl.constexpr,
    WORDS: tl.constexpr,
    B: tl.constexpr,
):
    rel = tl.program_id(0)
    batch = tl.program_id(1)
    base = tl.load(CU + batch).to(tl.int64)
    end = tl.load(CU + batch + 1).to(tl.int64)
    row = base + rel
    if row >= end:
        return
    group = base // RG + batch + rel // RG
    col = 4 * tl.arange(0, B)
    lim = W
    ix0 = tl.load(INDICES + row * SI + col, col < lim, -1)
    ix1 = tl.load(INDICES + row * SI + col + 1, col + 1 < lim, -1)
    ix2 = tl.load(INDICES + row * SI + col + 2, col + 2 < lim, -1)
    ix3 = tl.load(INDICES + row * SI + col + 3, col + 3 < lim, -1)
    regular = ((ix0 < 0) & (ix1 < 0) & (ix2 < 0) & (ix3 < 0)) | (
        (ix0 >= 0)
        & ((ix0 % 4) == 0)
        & (ix0 <= rel)
        & (ix1 <= rel)
        & (ix2 <= rel)
        & (ix3 <= rel)
        & ((ix1 == ix0 + 1) | (ix1 < 0))
        & ((ix2 == ix0 + 2) | (ix2 < 0))
        & ((ix3 == ix0 + 3) | (ix3 < 0))
    )
    nibble = (
        1
        + ((ix1 >= 0).to(tl.int32) << 1)
        + ((ix2 >= 0).to(tl.int32) << 2)
        + ((ix3 >= 0).to(tl.int32) << 3)
    )
    bits = nibble << ((rel % RG) * 4)
    mask = regular & (ix0 >= 0)
    word = tl.atomic_or(
        F + group * NB + tl.maximum(ix0, 0) // 4, bits, mask, sem="relaxed"
    )
    overflow = ((word & bits) != 0) & mask
    if tl.max((~regular | overflow).to(tl.int32), 0) | (
        tl.sum(mask.to(tl.int32), 0) == 0
    ):
        tl.atomic_or(BAD + group, 1, sem="relaxed")


@triton.jit
def _compact_base(
    F,
    META,
    NORMALIZERS,
    NB: tl.constexpr,
    CAP: tl.constexpr,
    IB: tl.constexpr,
    B: tl.constexpr,
    PADDED: tl.constexpr,
):
    group = tl.program_id(0)
    pos = tl.arange(0, B)
    flags = tl.load(F + group * NB + pos, pos < NB, 0).to(tl.uint32)
    seen = flags != 0
    dst = tl.cumsum(seen.to(tl.int32), 0) - 1
    word = (flags << IB) | (pos.to(tl.uint32) << 2)
    tl.store(META + group * CAP + dst, word, seen)
    length = tl.sum(seen.to(tl.int32), 0)
    tl.store(NORMALIZERS + group, length)
    if PADDED:
        tail = tl.arange(0, 16)
        tl.store(
            META + group * CAP + length + tail, 0, tail < ((-length) & 15)
        )


@triton.jit
def _swizzle_group(cta, live, mp: tl.constexpr):
    chunk = cta // (2 * mp) * (2 * mp)
    column = cta % mp
    row = (cta % (2 * mp)) // mp
    return tl.where(chunk + 2 * mp <= live, chunk + 2 * column + row, cta)


@triton.jit
def _attention_cta_swizzle(
    Q,
    K,
    V,
    CU,
    META,
    NORMALIZERS,
    BAD,
    ALERT,
    OUT,
    SCALE,
    SQ: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
    SKH: tl.constexpr,
    SV: tl.constexpr,
    SVH: tl.constexpr,
    SO: tl.constexpr,
    SOH: tl.constexpr,
    KV: tl.constexpr,
    GQ: tl.constexpr,
    RG: tl.constexpr,
    BH: tl.constexpr,
    CAP: tl.constexpr,
    IB: tl.constexpr,
    ALIGNED: tl.constexpr,
    PADDED: tl.constexpr,
    MP: tl.constexpr,
):
    cta = tl.program_id(0)
    batch = tl.program_id(1) // KV
    kg = tl.program_id(1) % KV
    base = tl.load(CU + batch).to(tl.int64)
    end = tl.load(CU + batch + 1).to(tl.int64)
    if base + RG * cta >= end:
        return
    live = tl.cdiv((end - base).to(tl.int32), RG)
    rel = RG * _swizzle_group(cta, live, MP)
    g = base // RG + batch + rel // RG
    if tl.load(BAD + g):
        return
    words = tl.load(NORMALIZERS + g)
    if PADDED:
        bound = words
    else:
        bound = 4 * words
    c = tl.arange(0, 64)
    d = tl.arange(0, 64)
    h = tl.arange(0, BH)
    lane = c % 4
    last = (end - base).to(tl.int32) - 1
    k_root = K + base.to(tl.int64) * SK + kg * SKH
    v_root = V + base.to(tl.int64) * SV + kg * SVH
    if ALIGNED:
        last_base = last - lane
        k_lane = lane[:, None] * SK + d[None, :]
        v_lane = lane[:, None] * SV + d[None, :]
    row = base + rel + h // GQ
    head = kg * GQ + h % GQ
    present = (h < RG * GQ) & (row < end)
    query = Q + row[:, None] * SQ + head[:, None] * SH + d[None, :]
    q0 = tl.load(query + 0, present[:, None], 0.0)
    q1 = tl.load(query + 64, present[:, None], 0.0)
    q2 = tl.load(query + 128, present[:, None], 0.0)
    q3 = tl.load(query + 192, present[:, None], 0.0)
    score_scale = SCALE * 1.4426950408889634
    mass = tl.full((64, BH), 0.0, tl.float32)
    out0 = tl.full((64, BH), 0.0, tl.float32)
    out1 = tl.full((64, BH), 0.0, tl.float32)
    out2 = tl.full((64, BH), 0.0, tl.float32)
    out3 = tl.full((64, BH), 0.0, tl.float32)
    for start in range(0, bound, 16 if PADDED else 64):
        if PADDED:
            # The builder appends initialized zero words to this group's last
            # tile.
            idx = start + (c // 4)
            meta = tl.load(META + g * CAP + idx).to(tl.uint32)
        else:
            idx = (start + c) // 4
            meta = tl.load(META + g * CAP + idx, start + c < bound, 0).to(
                tl.uint32
            )
        cols = (meta & ((1 << IB) - 1)).to(tl.int32)
        word = (meta >> IB)[:, None]
        shift = lane[:, None] + (h // GQ)[None, :] * 4
        count = (word >> shift) & 1
        if ALIGNED:
            # min(block + lane, last) = min(block, last - lane) + lane.
            # Only the final valid element offset participates in pointer
            # arithmetic.
            token_base = tl.minimum(cols, last_base)
            k_offset = token_base[:, None] * SK + k_lane
            v_offset = token_base[:, None] * SV + v_lane
        else:
            token = tl.minimum(cols * 4 + lane, last)
            k_offset = token[:, None] * SK + d[None, :]
            v_offset = token[:, None] * SV + d[None, :]
        kaddr = k_root + k_offset
        dot = tl.dot(tl.load(kaddr), tl.trans(q0))
        dot = tl.dot(tl.load(kaddr + 64), tl.trans(q1), dot)
        dot = tl.dot(tl.load(kaddr + 128), tl.trans(q2), dot)
        dot = tl.dot(tl.load(kaddr + 192), tl.trans(q3), dot)
        score = dot * score_scale
        # For supported rows the exact unscaled result stays well within BF16
        # range.
        # A clamped score contributes >= 2**16 to its row denominator, so a
        # final
        # check identifies every affected row and invokes the stable fallback.
        exponent = tl.minimum(score - 24.0, 32.0)
        # Exponent 33 makes a valid subnormal-domain term trigger the
        # existing denominator upper-bound check and stable P fallback.
        native_exponent = tl.where(exponent < -126.0, 33.0, exponent)
        prob = tl.where(count > 0, tl.exp2(native_exponent), 0.0)
        vaddr = v_root + v_offset
        pv = prob.to(tl.bfloat16)
        out0 = tl.dot(tl.trans(tl.load(vaddr + 0)), pv, out0)
        out1 = tl.dot(tl.trans(tl.load(vaddr + 64)), pv, out1)
        out2 = tl.dot(tl.trans(tl.load(vaddr + 128)), pv, out2)
        out3 = tl.dot(tl.trans(tl.load(vaddr + 192)), pv, out3)
        mass = mass + prob
    den = tl.sum(mass, 0)
    unusual = present & (
        (den >= 4294967296.0) | (den < 5.421010862427522e-20) | (den != den)
    )
    failed = tl.max(unusual.to(tl.int32), 0)
    norm0 = tl.trans(out0 / den[None, :])
    norm1 = tl.trans(out1 / den[None, :])
    norm2 = tl.trans(out2 / den[None, :])
    norm3 = tl.trans(out3 / den[None, :])
    finite = (
        (tl.abs(norm0) < float("inf"))
        & (tl.abs(norm1) < float("inf"))
        & (tl.abs(norm2) < float("inf"))
        & (tl.abs(norm3) < float("inf"))
    ) | (~present[:, None])
    if failed | (~tl.min(tl.min(finite.to(tl.int32), 0), 0) & 1):
        tl.atomic_or(ALERT + g, 1, sem="relaxed")
        return
    dest = OUT + row[:, None] * SO + head[:, None] * SOH + d[None, :]
    tl.store(dest + 0, norm0, present[:, None])
    tl.store(dest + 64, norm1, present[:, None])
    tl.store(dest + 128, norm2, present[:, None])
    tl.store(dest + 192, norm3, present[:, None])


def qsa_sparse_ragged_prefill(q, k, v, indices, cu, max_q, scale=0.0625):
    """Packed cold Q/K/V share CU. Each selection is local to its own
    segment.
    """
    if (
        q.ndim != 3
        or k.ndim != 3
        or k.shape != v.shape
        or (q.shape[0] != k.shape[0])
        or (q.shape[-1] != 256)
        or (k.shape[-1] != 256)
        or (k.shape[1] == 0)
        or (q.shape[1] != k.shape[1] * 8)
        or (indices.ndim != 2)
        or (indices.shape[0] != q.shape[0])
        or (not indices.shape[1])
        or (cu.ndim != 1)
        or (cu.numel() < 2)
        or (q.device.type != "musa")
        or any((t.device != q.device for t in (k, v, indices, cu)))
        or any((t.dtype != torch.bfloat16 for t in (q, k, v)))
        or (indices.dtype != torch.int32)
        or (cu.dtype not in (torch.int32, torch.int64))
        or any((t.stride(-1) != 1 for t in (q, k, v, indices, cu)))
        or (max_q < 0)
    ):
        raise ValueError(
            "expected BF16 packed rows, eight query heads per KV head and "
            "contiguous per-row token IDs"
        )
    n, h, d = q.shape
    kv = k.shape[1]
    out = torch.empty_like(q)
    if n == 0:
        return out
    if not max_q:
        raise ValueError("max_q must cover the longest nonempty segment")
    rg = 4
    batches = cu.numel() - 1
    gq = h // kv
    ng = triton.cdiv(n, rg) + batches
    nb = triton.cdiv(max_q, 4)
    index_bits = max(1, (nb - 1).bit_length()) + 2
    cap = 16 * triton.cdiv(min(nb, rg * triton.cdiv(indices.shape[-1], 4)), 16)
    zero = torch.zeros(d, dtype=q.dtype, device=q.device)
    width = indices.shape[-1]
    if index_bits > 16:
        _head_p[max_q, batches * kv](
            q,
            k,
            v,
            zero,
            indices,
            cu,
            out,
            scale,
            SQ0=q.stride(0),
            SQ1=q.stride(1),
            SKT=k.stride(0),
            SVT=v.stride(0),
            SI=indices.stride(0),
            SO0=out.stride(0),
            SO1=out.stride(1),
            WIDTH=width,
            BN=64,
            BH=max(16, triton.next_power_of_2(gq)),
            GQ=gq,
            KV=kv,
            KGH=k.stride(1),
            VGH=v.stride(1),
            num_warps=4,
            num_stages=1,
        )
        return out
    opts = dict(dtype=torch.int32, device=q.device)
    flags = torch.zeros((ng, nb), **opts)
    repair = torch.zeros(ng, **opts)
    lengths = torch.empty(ng, **opts)
    metadata = torch.empty((ng, cap), **opts)
    _count[max_q, batches](
        indices,
        cu,
        flags,
        repair,
        nb,
        width,
        indices.stride(0),
        rg,
        1,
        triton.next_power_of_2(triton.cdiv(width, 4)),
        num_warps=4,
    )
    _compact_base[ng,](
        flags,
        metadata,
        lengths,
        nb,
        cap,
        index_bits,
        triton.next_power_of_2(nb),
        True,
        num_warps=8,
    )
    _attention_cta_swizzle[triton.cdiv(max_q, rg), batches * kv](
        q,
        k,
        v,
        cu,
        metadata,
        lengths,
        repair,
        repair,
        out,
        scale,
        *q.stride()[:2],
        *k.stride()[:2],
        *v.stride()[:2],
        *out.stride()[:2],
        kv,
        gq,
        rg,
        max(16, triton.next_power_of_2(rg * gq)),
        cap,
        index_bits,
        True,
        True,
        torch.musa.get_device_properties(q.device).multi_processor_count,
        num_warps=8,
        num_stages=1,
        exp2_vector_width=4,
        exp2_native=True,
    )
    _head_p[max_q, batches * kv](
        q,
        k,
        v,
        zero,
        indices,
        cu,
        out,
        scale,
        SQ0=q.stride(0),
        SQ1=q.stride(1),
        SKT=k.stride(0),
        SVT=v.stride(0),
        SI=indices.stride(0),
        SO0=out.stride(0),
        SO1=out.stride(1),
        WIDTH=width,
        BN=64,
        BH=max(16, triton.next_power_of_2(gq)),
        GQ=gq,
        KV=kv,
        KGH=k.stride(1),
        VGH=v.stride(1),
        BAD=repair,
        RG=rg,
        num_warps=4,
        num_stages=1,
    )
    return out


__all__ = ["qsa_sparse_ragged_prefill"]

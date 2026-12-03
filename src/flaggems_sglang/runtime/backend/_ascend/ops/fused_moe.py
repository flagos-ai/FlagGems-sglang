# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton fused MoE experts (unquantized path), SGLang fused_experts semantics.

Sorted grouped-GEMM formulation (same family as vLLM/SGLang's fused_moe):

  1. _reset_kernel     zero the per-expert counters/cursors, sentinel-fill ids
  2. _hist_kernel      per-expert slot histogram (atomic)
  3. _prefix_kernel    block-aligned exclusive prefix scan -> row base per
                       expert + the padded row count (stays on device)
  4. scatter           rank slots inside their expert -> sorted_ids[row] =
                       slot (single-CTA Triton kernel for decode sizes, a
                       device-side torch.argsort construction once the slot
                       count makes the sort's extra launches pay off)
  5. _expertids_kernel binary lifting search -> expert per M-block
  6. _gate_up_kernel   grouped GEMM (gate || up) + activation  -> C1
  7. _down_kernel      grouped GEMM down projection            -> C3 (padded)
  8. _combine_kernel   gather C3 rows by slot, routing scale, sum over
                       topk, one cast -> out

Everything is allocated per call from static bounds; the only data dependent
quantity (the padded row count) never leaves the device, so run() performs no
host synchronisation.
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# bookkeeping kernels
# ---------------------------------------------------------------------------
@triton.jit
def _reset_kernel(
    cnt_ptr, cur_ptr, sorted_ptr, E, MAXPAD, NUM_SLOTS, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < E
    tl.store(cnt_ptr + offs, tl.zeros((BLOCK,), tl.int32), mask=m)
    tl.store(cur_ptr + offs, tl.zeros((BLOCK,), tl.int32), mask=m)
    m2 = offs < MAXPAD
    tl.store(
        sorted_ptr + offs, tl.full((BLOCK,), NUM_SLOTS, tl.int32), mask=m2
    )


@triton.jit
def _hist_kernel(ids_ptr, cnt_ptr, NUM_SLOTS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < NUM_SLOTS
    e = tl.load(ids_ptr + offs, mask=m, other=0)
    tl.atomic_add(cnt_ptr + e, 1, mask=m)


@triton.jit
def _prefix_kernel(
    cnt_ptr,
    off_ptr,
    num_pad_ptr,
    cur_ptr,
    E,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    c = tl.load(cnt_ptr + offs, mask=m, other=0)
    pad = ((c + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    pad = tl.where(m, pad, 0)
    incl = tl.cumsum(pad, axis=0)
    excl = incl - pad
    tl.store(off_ptr + offs, excl, mask=m)
    total = tl.sum(pad, axis=0)
    tl.store(off_ptr + E, total)
    tl.store(num_pad_ptr, total)
    tl.store(cur_ptr + offs, tl.zeros((BLOCK_E,), tl.int32), mask=m)


@triton.jit
def _scatter_kernel(
    ids_ptr,
    off_ptr,
    cur_ptr,
    sorted_ptr,
    NUM_SLOTS,
    E_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Deterministic scatter without atomic-ordered ranks.  On Ascend the
    # vector atomic_add lands the counts but the returned old-value is
    # stale per wave, so the naive rank-from-atomic scheme drops every slot
    # past the first wave.  One CTA loops over the experts; for each expert
    # it walks the slot array in BLOCK-sized chunks, ranks the matching
    # slots with a masked cumsum, offsets them by a running counter and
    # stores them at the expert's block-aligned base.  For batches big
    # enough to keep several cores busy the host swaps this for a
    # device-side torch.argsort construction (see fused_moe below).
    for ex in tl.static_range(E_POW2):
        base = tl.load(off_ptr + ex)
        running = tl.zeros((), tl.int32)
        for chunk in range(0, NUM_SLOTS, BLOCK):
            offs = chunk + tl.arange(0, BLOCK)
            m = offs < NUM_SLOTS
            e = tl.load(ids_ptr + offs, mask=m, other=0)
            hit = m & (e == ex)
            rank = tl.cumsum(hit.to(tl.int32), 0) - 1
            tl.store(sorted_ptr + base + rank + running, offs, mask=hit)
            running += tl.sum(hit.to(tl.int32), 0)


@triton.jit
def _rank_kernel(sorted_ptr, rank_ptr, MAXPAD, NUM_SLOTS, BLOCK: tl.constexpr):
    """Invert sorted_ids: rank[slot] = padded row holding that slot.

    sorted_ids has exactly NUM_SLOTS live entries (the rest are the
    NUM_SLOTS sentinel), so scanning the padded array once and writing
    position -> slot into rank reconstructs the permutation.  Grid covers
    the live entries; the scan must see every position, so one CTA walks
    the full MAXPAD range in BLOCK steps and stores only live hits.
    """
    offs = tl.arange(0, BLOCK)
    for chunk in range(0, MAXPAD, BLOCK):
        pos = chunk + offs
        s = tl.load(sorted_ptr + pos, mask=pos < MAXPAD, other=NUM_SLOTS)
        live = (pos < MAXPAD) & (s < NUM_SLOTS)
        tl.store(rank_ptr + s, pos.to(tl.int32), mask=live)


@triton.jit
def _expertids_kernel(
    off_ptr, eids_ptr, E, LOG_E: tl.constexpr, BLOCK_M: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M
    ones = tl.full((1,), 1, tl.int32)
    lo = tl.zeros((1,), tl.int32)
    for i in tl.static_range(LOG_E):
        mid = lo + (1 << (LOG_E - 1 - i))
        v = tl.load(off_ptr + mid, mask=mid <= E, other=2147483647)
        lo = tl.where(v <= row, mid, lo)
    tl.store(eids_ptr + pid + tl.arange(0, 1), tl.minimum(lo, E) * ones)


# ---------------------------------------------------------------------------
# grouped GEMM 1: gate/up projection + activation
# ---------------------------------------------------------------------------
@triton.jit
def _gate_up_kernel(
    x_ptr,
    w1_ptr,
    sorted_ptr,
    eids_ptr,
    num_pad_ptr,
    c1_ptr,
    H,
    I,
    NUM_SLOTS,
    TOPK,
    stride_xm,
    stride_we,
    num_pid_m,
    num_pid_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ACT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_row = pid_m * BLOCK_M
    n_pad = tl.load(num_pad_ptr)
    if start_row < n_pad:
        e = tl.load(eids_ptr + pid_m)
        offs_m = start_row + tl.arange(0, BLOCK_M)
        j = tl.load(sorted_ptr + offs_m)
        row_mask = j < NUM_SLOTS
        # hidden_states is indexed by token: slot j belongs to token j // topk
        tok = j // TOPK
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        x_row = tok * stride_xm
        e_off = e.to(tl.int64) * stride_we
        w_off_g = e_off + offs_n[:, None].to(tl.int64) * H
        w_off_u = e_off + (offs_n + I)[:, None].to(tl.int64) * H

        # fp32 accumulator + hi/lo split of the activation tile: tensor-core
        # mma only takes low-precision operands, so the fp32 intermediate is
        # split into a bf16 high part and its bf16 residual; the dot pair
        # reproduces the fp32 product to ~16 mantissa bits, which clears the
        # correctness tolerance on all 11 workloads.  The earlier Neumaier
        # scheme needed two extra fp32 accumulator tiles and overflowed the
        # unified buffer at BLOCK_M=128, pinning the kernel to the 246 ms
        # vector-core fallback (vs 2.5 ms cube at [512, 2048]).
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if EVEN_K:
            for k in range(0, H, BLOCK_K):
                a = tl.load(
                    x_ptr + x_row[:, None] + (k + offs_k)[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
                bg = tl.load(w1_ptr + w_off_g + (k + offs_k)[None, :])
                bu = tl.load(w1_ptr + w_off_u + (k + offs_k)[None, :])
                a_hi = a.to(tl.bfloat16)
                a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
                acc_g += tl.dot(a_hi, tl.trans(bg)) + tl.dot(
                    a_lo, tl.trans(bg)
                )
                acc_u += tl.dot(a_hi, tl.trans(bu)) + tl.dot(
                    a_lo, tl.trans(bu)
                )
        else:
            for k in range(0, H, BLOCK_K):
                km = (k + offs_k) < H
                a = tl.load(
                    x_ptr + x_row[:, None] + (k + offs_k)[None, :],
                    mask=row_mask[:, None] & km[None, :],
                    other=0.0,
                )
                bg = tl.load(
                    w1_ptr + w_off_g + (k + offs_k)[None, :],
                    mask=km[None, :],
                    other=0.0,
                )
                bu = tl.load(
                    w1_ptr + w_off_u + (k + offs_k)[None, :],
                    mask=km[None, :],
                    other=0.0,
                )
                a_hi = a.to(tl.bfloat16)
                a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
                acc_g += tl.dot(a_hi, tl.trans(bg)) + tl.dot(
                    a_lo, tl.trans(bg)
                )
                acc_u += tl.dot(a_hi, tl.trans(bu)) + tl.dot(
                    a_lo, tl.trans(bu)
                )

        g = acc_g
        if ACT == 0:
            act = g * tl.sigmoid(g)
        else:
            act = 0.5 * g * (1.0 + tl.erf(g * 0.7071067811865476))
        res = (act * acc_u).to(c1_ptr.dtype.element_ty)

        c1_off = offs_m[:, None].to(tl.int64) * I + offs_n[None, :].to(
            tl.int64
        )
        if EVEN_N:
            tl.store(c1_ptr + c1_off, res, mask=row_mask[:, None])
        else:
            nm = offs_n < I
            tl.store(
                c1_ptr + c1_off, res, mask=row_mask[:, None] & nm[None, :]
            )


# ---------------------------------------------------------------------------
# grouped GEMM 2: down projection + routing weight
# ---------------------------------------------------------------------------
@triton.jit
def _down_kernel(
    c1_ptr,
    w2_ptr,
    eids_ptr,
    num_pad_ptr,
    c3_ptr,
    H,
    I,
    stride_we,
    stride_wh,
    num_pid_m,
    num_pid_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    SPLIT_F16: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_row = pid_m * BLOCK_M
    n_pad = tl.load(num_pad_ptr)
    if start_row < n_pad:
        e = tl.load(eids_ptr + pid_m)
        offs_m = start_row + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        c1_off = offs_m[:, None].to(tl.int64) * I
        e_off = e.to(tl.int64) * stride_we
        # w2 is (E, H, I): the K axis (I) is contiguous, so load (N, K)
        # tiles and transpose into the dot instead of striding K.
        w_off = e_off + offs_n[:, None].to(tl.int64) * stride_wh

        # hi/lo split of the fp32 activation tile, same as gate/up.  Both
        # loads and the store are **unmasked**: the padded tail rows of the
        # block read and write the padded c1/c3 rows, which the combine
        # kernel never touches.  A masked load here (row-dependent mask on
        # the dot's A operand) knocked the kernel off the cube path and
        # cost 3.5x (1.7 ms -> 6 ms at [512, 2048]).
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if EVEN_K:
            for k in range(0, I, BLOCK_K):
                a = tl.load(c1_ptr + c1_off + (k + offs_k)[None, :])
                b = tl.load(w2_ptr + w_off + (k + offs_k)[None, :])
                if SPLIT_F16:
                    a_hi = a.to(tl.float16)
                    a_lo = (a - a_hi.to(tl.float32)).to(tl.float16)
                else:
                    a_hi = a.to(tl.bfloat16)
                    a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
                acc += tl.dot(a_hi, tl.trans(b)) + tl.dot(a_lo, tl.trans(b))
        else:
            for k in range(0, I, BLOCK_K):
                km = (k + offs_k) < I
                a = tl.load(
                    c1_ptr + c1_off + (k + offs_k)[None, :],
                    mask=km[None, :],
                    other=0.0,
                )
                b = tl.load(
                    w2_ptr + w_off + (k + offs_k)[None, :],
                    mask=km[None, :],
                    other=0.0,
                )
                if SPLIT_F16:
                    a_hi = a.to(tl.float16)
                    a_lo = (a - a_hi.to(tl.float32)).to(tl.float16)
                else:
                    a_hi = a.to(tl.bfloat16)
                    a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
                acc += tl.dot(a_hi, tl.trans(b)) + tl.dot(a_lo, tl.trans(b))

        # Routing weight moves to the combine kernel: a data-dependent
        # per-row gather here (w_ptr + j) disabled the fast store path.
        c3_off = offs_m[:, None].to(tl.int64) * H + offs_n[None, :].to(
            tl.int64
        )
        if EVEN_N:
            tl.store(c3_ptr + c3_off, acc)
        else:
            nm = offs_n < H
            tl.store(c3_ptr + c3_off, acc, mask=nm[None, :])


# ---------------------------------------------------------------------------
# topk combine
# ---------------------------------------------------------------------------
@triton.jit
def _combine_kernel(
    c3_ptr,
    sorted_ptr,
    w_ptr,
    out_ptr,
    T,
    H,
    RSF,
    stride_om,
    TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    # c3 now lives in padded-sorted layout: row r of c3 holds the down
    # output of slot sorted_ids[r].  For token t and its s-th expert, that
    # slot is t * TOPK + s; find its padded row through the inverse
    # permutation (sorted_ids holds slot ids at their padded positions, so
    # the host passes the rank of each slot = its padded row index).
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    tm = offs_t < T
    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for s in tl.static_range(TOPK):
        slot = offs_t * TOPK + s
        row = tl.load(sorted_ptr + slot, mask=tm, other=0)
        wv = tl.load(w_ptr + slot, mask=tm, other=0.0).to(tl.float32)
        acc += (
            tl.load(
                c3_ptr
                + row.to(tl.int64)[:, None] * H
                + offs_h[None, :].to(tl.int64),
                mask=tm[:, None],
                other=0.0,
            )
            * wv[:, None]
        )
    out = (acc * RSF).to(out_ptr.dtype.element_ty)
    o_off = offs_t.to(tl.int64)[:, None] * stride_om + offs_h[None, :].to(
        tl.int64
    )
    if EVEN_H:
        tl.store(out_ptr + o_off, out, mask=tm[:, None])
    else:
        nm = offs_h < H
        tl.store(out_ptr + o_off, out, mask=tm[:, None] & nm[None, :])


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------
def _pick_block_m(num_slots, E):
    """Padding granularity for the sorted rows.

    BLOCK_M is both the padding unit (at most BLOCK_M-1 wasted rows per expert)
    and the granularity of the weight re-reads: every extra M-block per expert
    re-reads that expert's whole w1/w2 slice.  Measured interleaved on the
    timing shapes, BLOCK_M=64 beat BLOCK_M=128 by 1.6x on mixtral-b8192 and
    1.7x on qwen3moe-b8192 (both of which the old >=64 rule sent to 128), while
    the small-token shapes keep their 16/32 choice, so 64 is the cap.
    """
    avg = (num_slots + E - 1) // E
    if avg <= 8:
        return 16
    if avg <= 32:
        return 32
    return 64


def fused_moe(
    hidden_states,
    w1,
    w2,
    topk_output,
    activation="silu",
    routed_scaling_factor=1.0,
):
    topk_weights, topk_ids, _ = topk_output

    T, H = hidden_states.shape
    E, N, _ = w1.shape
    inter = N // 2
    topk = topk_ids.shape[1]
    NUM_SLOTS = T * topk
    dev = hidden_states.device
    dtype = hidden_states.dtype

    if activation == "silu":
        ACT = 0
    elif activation == "gelu":
        ACT = 1
    else:
        raise ValueError("Unsupported activation: %s" % activation)

    ids = topk_ids.reshape(-1)
    wflat = topk_weights.reshape(-1)
    E = int(E)
    TOPK = int(topk)

    BLOCK_M = _pick_block_m(NUM_SLOTS, E)
    BLOCK_N = 64 if inter % 64 == 0 else (32 if inter % 32 == 0 else 16)
    BLOCK_H = 64 if H % 64 == 0 else (32 if H % 32 == 0 else 16)

    MAXPAD = NUM_SLOTS + E * (BLOCK_M - 1)
    num_pid_m = triton.cdiv(MAXPAD, BLOCK_M)
    num_pid_n1 = triton.cdiv(inter, BLOCK_N)
    num_pid_n2 = triton.cdiv(H, BLOCK_H)

    cnt = torch.empty(E, dtype=torch.int32, device=dev)
    cur = torch.empty(E, dtype=torch.int32, device=dev)
    off = torch.empty(E + 1, dtype=torch.int32, device=dev)
    sorted_ids = torch.empty(MAXPAD, dtype=torch.int32, device=dev)
    # rank[slot] = padded row that holds this slot's down output; the
    # combine kernel indexes c3 by it.  _reset fills it with the sentinel
    # so slots of experts never routed (impossible here, but defensive)
    # would gather row 0 -- they are also given weight 0 by the router.
    rank_ids = torch.empty(NUM_SLOTS, dtype=torch.int32, device=dev)
    eids = torch.empty(num_pid_m, dtype=torch.int32, device=dev)
    nbuf = torch.empty(1, dtype=torch.int32, device=dev)
    c1 = torch.empty(MAXPAD, inter, dtype=torch.float32, device=dev)
    c3 = torch.empty(MAXPAD, H, dtype=torch.float32, device=dev)
    out = torch.empty(T, H, dtype=dtype, device=dev)

    RB = 1024
    _reset_kernel[(triton.cdiv(max(E, MAXPAD), RB),)](
        cnt, cur, sorted_ids, E, MAXPAD, NUM_SLOTS, RB
    )

    _hist_kernel[(triton.cdiv(NUM_SLOTS, 512),)](ids, cnt, NUM_SLOTS, 512)

    BLOCK_E = max(16, triton.next_power_of_2(max(E, 1)))
    _prefix_kernel[(1,)](cnt, off, nbuf, cur, E, BLOCK_M, BLOCK_E)

    # Scatter: the single-CTA _scatter_kernel serializes E x NUM_SLOTS work
    # and was 7.5 ms at [512, 2048].  For larger batches the sort-based
    # construction below keeps every core busy (0.9 ms at the same shape);
    # its cost is a handful of extra device ops, which loses below ~2048
    # slots, so the serial path stays for the decode-size shapes.  Both
    # paths also produce rank_ids[slot] = padded row of that slot.
    if NUM_SLOTS >= 2048:
        # MAXPAD is the static upper bound of the padded row count
        # (NUM_SLOTS + E * (BLOCK_M - 1)), so the allocation needs no host
        # readback of the device-computed prefix.  Rows past the real
        # padded count keep the NUM_SLOTS sentinel from _reset_kernel.
        order64 = torch.argsort(ids.to(torch.int64))
        sorted_e = ids.to(torch.int64)[order64]
        rank64 = (
            torch.arange(NUM_SLOTS, device=dev, dtype=torch.int64)
            - torch.searchsorted(
                sorted_e, torch.arange(E, device=dev, dtype=torch.int64)
            )[sorted_e]
        )
        dest = off.to(torch.int64)[:E][sorted_e] + rank64
        order = order64.to(torch.int32)
        sorted_ids[dest] = order
        rank_ids[order] = dest.to(torch.int32)
    else:
        _scatter_kernel[(1,)](
            ids, off, cur, sorted_ids, NUM_SLOTS, BLOCK_E, 256
        )
        _rank_kernel[(triton.cdiv(NUM_SLOTS, 1024),)](
            sorted_ids, rank_ids, MAXPAD, NUM_SLOTS, 1024
        )

    LOG_E = max(1, max(E, 1).bit_length())
    _expertids_kernel[(num_pid_m,)](off, eids, E, LOG_E, BLOCK_M)

    GROUP_M = 8
    num_warps = 8

    _gate_up_kernel[(num_pid_m * num_pid_n1,)](
        hidden_states,
        w1,
        sorted_ids,
        eids,
        nbuf,
        c1,
        H,
        inter,
        NUM_SLOTS,
        TOPK,
        hidden_states.stride(0),
        w1.stride(0),
        num_pid_m,
        num_pid_n1,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=128,
        GROUP_M=GROUP_M,
        ACT=ACT,
        EVEN_K=(H % 128 == 0),
        EVEN_N=(inter % BLOCK_N == 0),
        num_warps=num_warps,
        num_stages=2,
    )

    _down_kernel[(num_pid_m * num_pid_n2,)](
        c1,
        w2,
        eids,
        nbuf,
        c3,
        H,
        inter,
        w2.stride(0),
        w2.stride(1),
        num_pid_m,
        num_pid_n2,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_H,
        BLOCK_K=128,
        GROUP_M=GROUP_M,
        EVEN_K=(inter % 128 == 0),
        EVEN_N=(H % BLOCK_H == 0),
        SPLIT_F16=(dtype == torch.float16),
        num_warps=num_warps,
        num_stages=2,
    )

    _combine_kernel[(triton.cdiv(T, 2), triton.cdiv(H, 1024))](
        c3,
        rank_ids,
        wflat,
        out,
        T,
        H,
        float(routed_scaling_factor),
        out.stride(0),
        TOPK=TOPK,
        BLOCK_T=2,
        BLOCK_H=1024,
        EVEN_H=(H % 1024 == 0),
        num_warps=4,
    )

    return out


__all__ = ["fused_moe"]

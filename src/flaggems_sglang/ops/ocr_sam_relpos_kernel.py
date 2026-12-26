"""The SAM global Attention kernel from the validated OCR runtime."""

import triton
import triton.language as tl


@triton.jit
def ocr_op065_sam_relpos(Q, K, V, RH, RW, O, N: tl.constexpr,
                     H: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, REDUCE_H: tl.constexpr, CACHE_W: tl.constexpr):
    # One head and one query tile. Read only the axis biases for each key tile.
    head = tl.program_id(1)
    query = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.arange(0, D)
    q = tl.load(Q + (head * N + query[:, None]) * D + column[None, :],
                query[:, None] < N, 0)
    max_score = tl.full((BM,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BM,), tl.float32)
    accum = tl.zeros((BM, D), tl.float32)
    if CACHE_W and W == BN:
        columns = tl.arange(0, BN)
        w_cache = tl.load(RW + (head * N + query[:, None]) * W + columns[None, :],
                          (query[:, None] < N) & (columns[None, :] < W), 0)
    for offset in range(tl.cdiv(N, BN)):
        key = offset * BN + tl.arange(0, BN)
        k = tl.load(K + (head * N + key[:, None]) * D + column[None, :],
                    key[:, None] < N, 0)
        v = tl.load(V + (head * N + key[:, None]) * D + column[None, :],
                    key[:, None] < N, 0)
        h_pos = key[None, :] // W
        if REDUCE_H:
            h_base = (offset * BN) // W
            h_address = RH + (head * N + query) * H + h_base
            h0 = tl.load(h_address, query < N, 0)
            if W == BN:
                h = h0[:, None]
            else:
                h1 = tl.load(h_address + 1, (query < N) & (h_base + 1 < H), 0)
                h2 = tl.load(h_address + 2, (query < N) & (h_base + 2 < H), 0)
                group = h_pos - h_base
                h = tl.where(group == 0, h0[:, None],
                             tl.where(group == 1, h1[:, None], h2[:, None]))
        else:
            h = tl.load(RH + (head * N + query[:, None]) * H + h_pos,
                        (query[:, None] < N) & (key[None, :] < N), 0)
        if CACHE_W:
            if W == BN:
                w = w_cache
            else:
                # For W=40 and BN=64, the largest starting column is 32.
                w_start = (offset * BN) % W
                columns = w_start + tl.arange(0, BN)
                w = tl.load(RW + (head * N + query[:, None]) * 96 + columns[None, :],
                            query[:, None] < N, 0)
        else:
            w = tl.load(RW + (head * N + query[:, None]) * W + key[None, :] % W,
                        (query[:, None] < N) & (key[None, :] < N), 0)
        # The service materializes this sum in BF16 before SDPA.
        bias = (h.to(tl.float32) + w.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        score = tl.dot(q, tl.trans(k)) * (D ** -0.5) + bias
        score = tl.where(key[None, :] < N, score, -float("inf"))
        next_max = tl.maximum(max_score, tl.max(score, axis=1))
        probs = tl.exp(score - next_max[:, None])
        decay = tl.exp(max_score - next_max)
        accum = accum * decay[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        normalizer = normalizer * decay + tl.sum(probs, axis=1)
        max_score = next_max
    tl.store(O + (head * N + query[:, None]) * D + column[None, :],
             accum / normalizer[:, None], query[:, None] < N)

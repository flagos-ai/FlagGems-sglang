# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""unpad_draft_extend_output - Ascend (Huawei) variant.

Semantics: ``out[beg:beg+s] = raw_out[b, :s]`` for every batch ``b``, where
``beg = cu_seqlens_q[b]`` and ``s = seq_lens_q[b]``.

Two structural fast paths avoid the copy kernel entirely on the shapes where
the gathered result is layout-identical to the input:

  * every batch fully live (``sum == bs * token_per_batch``): the packed view
    of ``raw_out`` *is* the answer;
  * a single batch (``bs == 1``): the live rows are the contiguous prefix
    ``raw_out[0, :sum]``.

Both return views of ``raw_out`` with exactly the reference's values and cost
zero device work - the previous unconditonal kernel launch dominated this op
at these sizes (1.5-2us of launch floor against a 0.6us memcpy baseline).
``raw_out`` is treated as read-only by the contract of this op, as in SGLang.

Everything else keeps the shipped one-program-per-batch Triton copy (already
3-13x faster than the looping reference at bs>=8).
"""

import triton
import triton.language as tl

__all__ = ["unpad_draft_extend_output"]

_MAX_NB = 8  # batches per program at large bs
_MIN_CTAS = 32  # keep at least this many programs in flight


@triton.jit
def _copy_req(
    X,
    C,
    Y,
    BS,
    TH: tl.constexpr,
    HD: tl.constexpr,
    B: tl.constexpr,
    NB: tl.constexpr,
):
    pid = tl.program_id(0)
    for r in tl.static_range(NB):
        b = pid * NB + r
        if b < BS:
            c0 = tl.load(C + b)
            n = (tl.load(C + b + 1) - c0) * HD
            dst = c0 * HD
            for off in range(0, n, B):
                i = off + tl.arange(0, B)
                v = tl.load(X + b * TH + i, i < n, other=0)
                tl.store(Y + dst + i, v, i < n)


@triton.jit
def _copy(
    X,
    C,
    L,
    Y,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    CS: tl.constexpr,
    LS: tl.constexpr,
    CHUNKS: tl.constexpr,
    TOTAL: tl.constexpr,
    B: tl.constexpr,
    CLAMP: tl.constexpr,
):
    for pid in range(tl.program_id(0), TOTAL, tl.num_programs(0)):
        chunk = pid % CHUNKS
        row = pid // CHUNKS
        b = row // T
        t = row % T
        length = tl.load(L + b * LS)
        if t < length:
            start = tl.load(C + b * CS)
            i = chunk * B + tl.arange(0, B)
            if CLAMP:
                j = tl.minimum(i, H * D - 1)
                v = tl.load(X + b * S0 + t * S1 + (j // D) * S2 + (j % D) * S3)
            else:
                v = tl.load(
                    X + b * S0 + t * S1 + (i // D) * S2 + (i % D) * S3,
                    i < H * D,
                    other=0,
                )
            tl.store(Y + (start + t) * H * D + i, v, i < H * D)


def unpad_draft_extend_output(
    raw_out, cu_seqlens_q, seq_lens_q, sum_seq_lens_q
):
    """Gather the live rows of ``raw_out`` into a packed ``(sum, h, d)`` tensor.

    The two structural fast paths return **views** of ``raw_out``: the values
    match the reference exactly and the op treats ``raw_out`` as read-only
    (as in SGLang), but a caller that mutates the result in place would also
    mutate ``raw_out``.  Everything else copies through the Triton kernel
    below into fresh storage.
    """
    bs = seq_lens_q.shape[0]
    t, h, d = raw_out.shape[1:]
    if bs and t and sum_seq_lens_q == bs * t:
        # Every row is live: the flat packed view is the answer, no copy.
        return raw_out.reshape(bs * t, h, d)
    if bs == 1:
        # One batch: the live rows are the contiguous prefix of batch 0.
        return raw_out[0, :sum_seq_lens_q]
    out = raw_out.new_empty((sum_seq_lens_q, h, d))
    if bs and t and h and d and sum_seq_lens_q:
        if (
            raw_out.is_contiguous()
            and seq_lens_q.is_contiguous()
            and cu_seqlens_q.is_contiguous()
        ):
            # Block batches per program: more work per program beats more
            # programs on this device, while keeping enough programs in
            # flight for the small shapes.
            nb = max(1, min(_MAX_NB, (bs + _MIN_CTAS - 1) // _MIN_CTAS))
            _copy_req[(triton.cdiv(bs, nb),)](
                raw_out,
                cu_seqlens_q,
                out,
                bs,
                t * h * d,
                h * d,
                16384,
                NB=nb,
                num_warps=8 if nb >= 8 else 4,
            )
        else:
            block = min(triton.next_power_of_2(h * d), 4096)
            chunks = triton.cdiv(h * d, block)
            total = bs * t * chunks
            _copy[(min(total, 65535),)](
                raw_out,
                cu_seqlens_q,
                seq_lens_q,
                out,
                t,
                h,
                d,
                *raw_out.stride(),
                cu_seqlens_q.stride(0),
                seq_lens_q.stride(0),
                chunks,
                total,
                block,
                True,
                num_warps=2,
            )
    return out

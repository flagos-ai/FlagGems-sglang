# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Four-token KDA verification with contiguous per-value state rows on Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _chain(
    alog,
    bias,
    q,
    k,
    v,
    a,
    beta,
    source,
    src_ids,
    edges,
    scratch,
    dst_ids,
    out,
    sq: tl.constexpr,
    sk: tl.constexpr,
    sv: tl.constexpr,
    sa: tl.constexpr,
    sb: tl.constexpr,
    heads: tl.constexpr,
    pool_stride: tl.constexpr,
    scratch_stride: tl.constexpr,
    lower: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    val = tl.program_id(2) * tile + tl.arange(0, tile)
    key = tl.arange(0, 128)
    start = tl.load(edges + row)
    stop = tl.load(edges + row + 1)
    if start < stop:
        slot = tl.load(src_ids + row).to(tl.int64)
        dest = tl.load(dst_ids + row).to(tl.int64)
        elem = head * 16384 + val[:, None] * 128 + key[None, :]
        state = tl.full((tile, 128), 0.0, tl.float32)
        if slot >= 0:
            state = tl.load(source + slot * pool_stride + elem).to(tl.float32)
        log_scale = tl.exp(tl.load(alog + head).to(tl.float32))
        delta = tl.load(bias + head * 128 + key).to(tl.float32)
        for i in range(start, stop):
            qv = tl.load(q + i * sq + head * 128 + key).to(tl.float32)
            kv = tl.load(k + i * sk + head * 128 + key).to(tl.float32)
            vv = tl.load(v + i * sv + head * 128 + val).to(tl.float32)
            act = tl.load(a + i * sa + head * 128 + key).to(tl.float32)
            b = tl.load(beta + i * sb + head).to(tl.float32)
            gate = lower * tl.sigmoid(log_scale * (act + delta))
            qv = (
                qv / tl.sqrt(tl.sum(qv * qv, 0) + 1e-6)
            ) * 0.08838834764831845
            kv = kv / tl.sqrt(tl.sum(kv * kv, 0) + 1e-6)
            state *= tl.exp(gate)[None, :]
            correction = (vv - tl.sum(state * kv[None, :], 1)) * (
                1.0 / (1.0 + tl.exp(-b))
            )
            state += correction[:, None] * kv[None, :]
            output = tl.sum(state * qv[None, :], 1)
            tl.store(
                out + (i * heads + head) * 128 + val, output.to(tl.bfloat16)
            )
            if dest >= 0:
                tl.store(
                    scratch
                    + dest * scratch_stride
                    + (i - start) * heads * 16384
                    + elem,
                    state,
                )


def glm53_kda_verify(
    alog,
    bias,
    q,
    k,
    v,
    a,
    beta,
    source,
    src_ids,
    edges,
    scratch,
    dst_ids,
    lower_bound,
):
    """Run consecutive verify tokens and write up to four FP32 checkpoints per slot.

    q, k, v, a are [tokens, heads, 128] and beta is [tokens, heads].
    edges partitions tokens into chains of length 0–4. A negative source
    starts from zero; a negative destination suppresses checkpoint writes.
    Distinct live destination IDs and valid source/destination IDs are
    preconditions. Result is BF16, and the source cache is read-only.
    """
    if (
        q.ndim != 3
        or q.shape[2] != 128
        or q.shape[1] == 0
        or q.device.type != "npu"
    ):
        raise ValueError("expected token-major Ascend KDA tensors")
    tokens, heads, _ = q.shape
    rows = src_ids.numel()
    if (
        any(
            t.shape != q.shape or t.dtype != torch.bfloat16
            for t in (q, k, v, a)
        )
        or beta.shape != (tokens, heads)
        or beta.dtype != q.dtype
        or alog.shape != (heads,)
        or bias.shape != (heads, 128)
        or alog.dtype != torch.float32
        or bias.dtype != torch.float32
        or source.ndim != 4
        or source.shape[1:] != (heads, 128, 128)
        or scratch.ndim != 5
        or scratch.shape[1:] != (4, heads, 128, 128)
        or source.dtype != torch.float32
        or scratch.dtype != torch.float32
        or src_ids.shape != (rows,)
        or dst_ids.shape != (rows,)
        or edges.shape != (rows + 1,)
        or any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (src_ids, dst_ids, edges)
        )
        or any(
            t.device != q.device or not t.is_contiguous()
            for t in (
                alog,
                bias,
                q,
                k,
                v,
                a,
                beta,
                source,
                src_ids,
                edges,
                scratch,
                dst_ids,
            )
        )
    ):
        raise ValueError(
            "expected contiguous KDA inputs and FP32 checkpoint buffers"
        )
    output = torch.empty_like(q)
    if rows and tokens:
        tile = 32
        with torch.npu.device(q.device):
            _chain[(rows, heads, 128 // tile)](
                alog,
                bias,
                q,
                k,
                v,
                a,
                beta,
                source,
                src_ids,
                edges,
                scratch,
                dst_ids,
                output,
                q.stride(0),
                k.stride(0),
                v.stride(0),
                a.stride(0),
                beta.stride(0),
                heads,
                source.stride(0),
                scratch.stride(0),
                lower_bound,
                tile,
                enable_fp_fusion=False,
                multibuffer=False,
            )
    return output


__all__ = ["glm53_kda_verify"]

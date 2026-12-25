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

"""Verbatim SGLang kpool tail-write and compression implementation.

Source: sglang/srt/layers/attention/nsa/kpool/kernels.py, bc3ca56c50b1.
Source SHA256: 18626aabd83127fe452bbe16a31e5207cf875a54d776717cc3f497e944175913.
"""

import json
import os
import threading
import time
from typing import Optional

import torch
import triton
import triton.language as tl

INDEX_HEAD_DIM = 128

_KPOOL_CALL_LOG_LOCK = threading.Lock()
_KPOOL_CALL_LOG_COUNTS: dict[str, int] = {}


def _kpool_call_log_value(value):
    if isinstance(value, torch.Tensor):
        return {
            "type": "torch.Tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "stride": list(value.stride()),
            "is_contiguous": value.is_contiguous(),
            "requires_grad": value.requires_grad,
        }

    value_type = f"{type(value).__module__}.{type(value).__qualname__}"
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"type": value_type, "value": value}

    result = {"type": value_type, "value": repr(value)}
    for attr in ("index_kpool", "slots_per_page"):
        if hasattr(value, attr):
            attr_value = getattr(value, attr)
            if isinstance(attr_value, (bool, int, float, str)):
                result[attr] = attr_value
            else:
                result[attr] = repr(attr_value)
    return result


def _log_kpool_wrapper_call(function_name: str, **kwargs) -> None:
    log_path = os.environ.get("SGLANG_KPOOL_CALL_LOG")
    if not log_path:
        return

    try:
        max_calls = int(os.environ.get("SGLANG_KPOOL_CALL_LOG_MAX", "512"))
    except ValueError:
        max_calls = 512

    with _KPOOL_CALL_LOG_LOCK:
        call_index = _KPOOL_CALL_LOG_COUNTS.get(function_name, 0)
        if call_index > max_calls:
            return
        _KPOOL_CALL_LOG_COUNTS[function_name] = call_index + 1

        if call_index == max_calls:
            record = {
                "event": "limit_reached",
                "function": function_name,
                "pid": os.getpid(),
                "max_calls": max_calls,
            }
        else:
            try:
                is_capturing = bool(torch.cuda.is_current_stream_capturing())
            except Exception as exc:
                is_capturing = f"unavailable:{type(exc).__name__}"
            record = {
                "event": "call",
                "timestamp_ns": time.time_ns(),
                "function": function_name,
                "call_index": call_index,
                "pid": os.getpid(),
                "rank": os.environ.get("RANK"),
                "local_rank": os.environ.get("LOCAL_RANK"),
                "is_cuda_graph_capturing": is_capturing,
                "args": {
                    name: _kpool_call_log_value(value)
                    for name, value in kwargs.items()
                },
            }

        line = (
            json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
        ).encode()
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)


@triton.jit
def _hadamard128_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x3 = tl.reshape(x, (GROUPS, 2, STRIDE))
    x3 = tl.trans(x3, 0, 2, 1)
    a, b = tl.split(x3)
    x3 = tl.join(a + b, a - b)
    x3 = tl.trans(x3, 0, 2, 1)
    return tl.reshape(x3, (128,))


@triton.jit
def _hadamard128(x):
    x = _hadamard128_stage(x, 64, 1)
    x = _hadamard128_stage(x, 32, 2)
    x = _hadamard128_stage(x, 16, 4)
    x = _hadamard128_stage(x, 8, 8)
    x = _hadamard128_stage(x, 4, 16)
    x = _hadamard128_stage(x, 2, 32)
    x = _hadamard128_stage(x, 1, 64)
    return x * 0.08838834764831845


@triton.jit
def _round_to_nearest_int(x):
    return tl.where(x >= 0.0, tl.floor(x + 0.5), tl.ceil(x - 0.5))


@triton.jit
def _hadamard_quantize_int8(acc, denom, ROUND_SCALE: tl.constexpr):
    """Normalize -> bf16 round-trip -> Hadamard rotate -> bf16 round-trip
    -> int8 quantize. Returns (quantized, scale)."""
    x = (acc / denom).to(tl.bfloat16).to(tl.float32)
    x = _hadamard128(x).to(tl.bfloat16).to(tl.float32)

    int8_max_inv = 1.0 / 127.0
    absmax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(absmax * int8_max_inv)))
    else:
        scale = absmax * int8_max_inv

    quantized = tl.minimum(tl.maximum(x / scale, -127.0), 127.0)
    quantized = _round_to_nearest_int(quantized).to(tl.int8)
    return quantized, scale


@triton.jit
def _kpool_write_tail_and_maybe_compress_kernel(
    # Inputs.
    key_ptr,  # bf16 [B*N, head_dim]
    score_ptr,  # bf16 [B*N, head_dim]
    tail_k_ptr,  # bf16 [req_pool, TAIL_SIZE, head_dim]
    tail_score_ptr,  # bf16 same shape
    ape_ptr,  # fp32 [POOL_SIZE, head_dim]
    # Plan tensors from update_kpool_write_plan_cuda_graph.
    req_pool_indices_ptr,  # int64 [B]
    write_start_ptr,  # int32 [B] -- decode: positions[b]; verify: committed[b]
    tail_logical_start_ptr,  # int32 [B * MAX_CLOSED_POOLS]
    write_loc_ptr,  # int64 [B * MAX_CLOSED_POOLS]
    # Padding sentinel: out_cache_loc[b*N] == 0 means batch b is a
    # cuda-graph padded slot (the cache allocator reserves slot 0 as a
    # dummy sink, see NSATokenToKVPool init -- "padded slot 0 is used for
    # writing dummy outputs from padded tokens"). Without this gate,
    # padded batches would write garbage drafts into tail[req=0, ...] and
    # poison req 0's tail ring across the whole forward.
    out_cache_loc_ptr,  # int64 [B*N]
    # V2-only: effective_n_per_batch[b] = accept_length[b] (which v2
    # emits already including the bonus "next" token; the real advance),
    # used to gate compress to the REAL advance (vs the full N drafts).
    # nullptr -> ``HAS_EFFECTIVE_N=False`` and the kernel falls back to N
    # as the gate window (verify / decode behavior).
    effective_n_ptr,  # int32 [B] or null
    # Compress sink.
    buf_i8_ptr,
    buf_fp32_ptr,
    # Strides.
    key_stride_0,
    score_stride_0,
    tail_stride_0,
    tail_stride_1,
    ape_stride_0,
    # Constexprs.
    N: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SLOTS_PER_PAGE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    HAS_EFFECTIVE_N: tl.constexpr,
    MAX_CLOSED_POOLS: tl.constexpr,
):
    """Per-batch program: write N tokens to tail ring then compress closed pools.

    Pool-close gating: ``(write_start + N) // POOL_SIZE > write_start // POOL_SIZE``.
    Under EAGLE topk=1 chain-only, each batch closes up to
    ``ceil(N / POOL_SIZE)`` pools. Padded batches (``out_cache_loc[b*N] == 0``,
    the reserved sink) early-return to avoid poisoning req=0's tail.
    """
    b = tl.program_id(0)
    # Padded-batch gate: any draft of this batch landing at the reserved
    # sink slot 0 means the whole batch is padding. Skip both write and
    # compress so req=0's real tail data stays untouched.
    cache_loc_0 = tl.load(out_cache_loc_ptr + b * N)
    if cache_loc_0 == 0:
        return

    req = tl.load(req_pool_indices_ptr + b)
    write_start = tl.load(write_start_ptr + b)

    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM

    # ----- Step 1: write N tokens into the tail ring. -----
    for i_n in tl.static_range(0, N):
        row = b * N + i_n
        k = tl.load(key_ptr + row * key_stride_0 + offs, mask=dim_mask)
        s = tl.load(score_ptr + row * score_stride_0 + offs, mask=dim_mask)
        phys = (write_start + i_n) % TAIL_SIZE
        dst = req * tail_stride_0 + phys * tail_stride_1 + offs
        tl.store(tail_k_ptr + dst, k, mask=dim_mask)
        tl.store(tail_score_ptr + dst, s, mask=dim_mask)

    # ----- Step 2: if a pool closed, compress it from the tail. -----
    # gate_n: window we treat as "committed" for compress purposes.
    #   verify/decode: full N drafts ("assume all accepted").
    #   v2: accept_length (already includes the bonus token; the REAL
    #       advance). Rejected drafts past the accept frontier get their
    #       tail K overwritten by the next round's V2 write before any
    #       reader needs them, so deferring compress is safe and uses
    #       real (not speculative) K when the pool finally crosses.
    if HAS_EFFECTIVE_N:
        gate_n = tl.load(effective_n_ptr + b).to(tl.int32)
    else:
        gate_n = N
    gate_n = tl.minimum(tl.maximum(gate_n, 0), N)
    base_pool = write_start // POOL_SIZE
    n_pool = (write_start + gate_n) // POOL_SIZE - base_pool
    if n_pool == 0:
        return

    for i_pool in tl.static_range(0, MAX_CLOSED_POOLS):
        if i_pool < n_pool:
            plan_row = b * MAX_CLOSED_POOLS + i_pool
            base = tl.load(tail_logical_start_ptr + plan_row)
            m = tl.full((BLOCK_D,), -float("inf"), tl.float32)
            acc = tl.full((BLOCK_D,), 0.0, tl.float32)
            denom = tl.full((BLOCK_D,), 0.0, tl.float32)
            for slot in tl.static_range(0, POOL_SIZE):
                phys = (base + slot) % TAIL_SIZE
                off = req * tail_stride_0 + phys * tail_stride_1 + offs
                score = tl.load(
                    tail_score_ptr + off, mask=dim_mask, other=0.0
                ).to(tl.float32)
                k_ld = tl.load(tail_k_ptr + off, mask=dim_mask, other=0.0).to(
                    tl.float32
                )
                score += tl.load(
                    ape_ptr + slot * ape_stride_0 + offs,
                    mask=dim_mask,
                    other=0.0,
                ).to(tl.float32)
                new_m = tl.maximum(m, score)
                rescale = tl.exp(m - new_m)
                prob = tl.exp(score - new_m)
                denom = denom * rescale + prob
                acc = acc * rescale + k_ld * prob
                m = new_m

            quantized, scale = _hadamard_quantize_int8(acc, denom, ROUND_SCALE)
            loc = tl.load(write_loc_ptr + plan_row)
            loc_page_index = loc // SLOTS_PER_PAGE
            loc_token_offset_in_page = loc % SLOTS_PER_PAGE
            out_k_offsets = (
                loc_page_index * BUF_NUMEL_PER_PAGE
                + loc_token_offset_in_page * HEAD_DIM
                + offs
            )
            out_s_offset = (
                loc_page_index * BUF_NUMEL_PER_PAGE // 4
                + S_OFFSET_NBYTES_IN_PAGE // 4
                + loc_token_offset_in_page
            )
            tl.store(buf_i8_ptr + out_k_offsets, quantized, mask=dim_mask)
            tl.store(buf_fp32_ptr + out_s_offset, scale)


def kpool_write_tail_and_maybe_compress(
    pool,
    buf: torch.Tensor,
    key: torch.Tensor,
    score: torch.Tensor,
    tail_k: torch.Tensor,
    tail_score: torch.Tensor,
    ape: torch.Tensor,
    req_pool_indices: torch.Tensor,
    write_start: torch.Tensor,
    tail_logical_start: torch.Tensor,
    write_loc: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_draft_tokens: int,
    round_scale: bool,
    effective_n_per_batch: Optional[torch.Tensor] = None,
) -> None:
    """Fused kpool tail-write + closed-pool compress.

    Unified entry point for decode (``num_draft_tokens=1``),
    target_verify and draft_extend_v2 (``num_draft_tokens=N``). Per-batch
    program: write N tokens to tail then compress a closed pool if the
    "real advance" window crossed a pool boundary.

    ``effective_n_per_batch`` (v2 only): int32 [B], the per-batch real
    advance ?for v2 this is ``spec_info.accept_length``, which v2 emits
    already including the bonus "next" token. When provided, compress is
    gated on ``(write_start + effective_n[b]) // P > write_start // P``;
    when None the gate uses full N (verify "assume all accepted" semantics).

    ``write_start``: decode = positions[b] (= seq_lens[b] - 1);
    verify = committed_seq_lens[b] (= seq_lens[b]);
    v2 = seq_lens[b] - N (= committed_after_verify).

    Cuda-graph padding: ``out_cache_loc[b*N] == 0`` flags padded batches
    (cache slot 0 is the reserved sink); the kernel skips both write and
    compress so padded batches don't poison req=0's tail ring.
    """
    _log_kpool_wrapper_call(
        "kpool_write_tail_and_maybe_compress",
        pool=pool,
        buf=buf,
        key=key,
        score=score,
        tail_k=tail_k,
        tail_score=tail_score,
        ape=ape,
        req_pool_indices=req_pool_indices,
        write_start=write_start,
        tail_logical_start=tail_logical_start,
        write_loc=write_loc,
        out_cache_loc=out_cache_loc,
        num_draft_tokens=num_draft_tokens,
        round_scale=round_scale,
        effective_n_per_batch=effective_n_per_batch,
    )
    bn = key.shape[0]
    if bn == 0:
        return
    bs = bn // num_draft_tokens

    # Plan tensors (req_pool_indices / write_start / tail_logical_start /
    # write_loc) and out_cache_loc are always allocated contiguous; only
    # key/score may be views from the caller, so guard those.
    key = key.contiguous()
    score = score.contiguous()
    slots_per_page = pool.slots_per_page
    buf_i8 = buf.view(torch.int8)
    buf_fp32 = buf.view(torch.float32)

    _kpool_write_tail_and_maybe_compress_kernel[(bs,)](
        key,
        score,
        tail_k,
        tail_score,
        ape,
        req_pool_indices,
        write_start,
        tail_logical_start,
        write_loc,
        out_cache_loc,
        effective_n_per_batch,
        buf_i8,
        buf_fp32,
        key.stride(0),
        score.stride(0),
        tail_k.stride(0),
        tail_k.stride(1),
        ape.stride(0),
        N=num_draft_tokens,
        POOL_SIZE=pool.index_kpool,
        TAIL_SIZE=tail_k.shape[1],
        HEAD_DIM=INDEX_HEAD_DIM,
        BLOCK_D=triton.next_power_of_2(INDEX_HEAD_DIM),
        SLOTS_PER_PAGE=slots_per_page,
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        S_OFFSET_NBYTES_IN_PAGE=slots_per_page * INDEX_HEAD_DIM,
        ROUND_SCALE=round_scale,
        HAS_EFFECTIVE_N=effective_n_per_batch is not None,
        MAX_CLOSED_POOLS=max(1, write_loc.numel() // bs),
    )


__all__ = ["kpool_write_tail_and_maybe_compress"]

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

"""SGLang Triton baseline for round-robin query splitting."""

from typing import List, Tuple

import torch
import triton
import triton.language as tl

_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_MAX_CP_SIZE = (1 << 31) - 1


@triton.jit(
    do_not_specialize=["tokens", "in_stride", "cp_size", "cp_rank"],
    do_not_specialize_on_alignment=["in_seqs_ptr"],
)
def nsa_cp_round_robin_split_q_seqs_kernel(
    in_seqs_ptr,
    out_seqs_ptr,
    bs_idx_ptr,
    tokens,
    in_stride,
    cp_size,
    cp_rank,
):
    # The running total is accumulated in int64 so int64 inputs or an int32
    # prefix beyond 2**31 do not wrap; the carry is always < cp_size, so it
    # stays int32 and the loop-carried type is consistent.
    extra_seq = tl.zeros((), tl.int32)
    bs_idx = 0
    for bs in range(tokens):
        cur_len = tl.load(in_seqs_ptr + bs.to(tl.int64) * in_stride).to(
            tl.int64
        )
        cur_len += extra_seq
        cur_seq = cur_len // cp_size + (cur_len % cp_size > cp_rank)
        if cur_seq > 0:
            tl.store(bs_idx_ptr + bs_idx, bs)
            tl.store(out_seqs_ptr + bs_idx, cur_seq)
            bs_idx += 1
        extra_seq = (cur_len - cur_seq * cp_size).to(tl.int32)


def _resolve_cp_size_and_rank(cp_size, rank):
    if cp_size is None or rank is None:
        from sglang.srt.layers import dp_attention

        if hasattr(dp_attention, "get_attention_cp_size"):
            default_cp = dp_attention.get_attention_cp_size()
            default_rank = dp_attention.get_attention_cp_rank()
        else:
            parallel = dp_attention.get_parallel()
            default_cp = parallel.attn_cp_size
            default_rank = parallel.attn_cp_rank
        cp_size = default_cp if cp_size is None else cp_size
        rank = default_rank if rank is None else rank
    cp_val, rank_val = int(cp_size), int(rank)
    if not (0 <= rank_val < cp_val <= _MAX_CP_SIZE):
        raise ValueError(f"Invalid cp_size={cp_val}, rank={rank_val}")
    return cp_val, rank_val


def _validate_extend_seqs(extend_seqs) -> None:
    if not isinstance(extend_seqs, torch.Tensor):
        raise TypeError("extend_seqs must be a torch.Tensor")
    if extend_seqs.ndim == 0:
        raise TypeError("len() of a 0-d tensor")
    if extend_seqs.ndim != 1:
        raise ValueError(f"extend_seqs must be 1-D, got {extend_seqs.ndim}")
    if extend_seqs.dtype not in _INT_DTYPES:
        raise TypeError(f"Unsupported extend_seqs dtype: {extend_seqs.dtype}")


def _split_cpu(extend_seqs, cp_size, cp_rank):
    extra_seq = 0
    q_seqs = []
    for cur_len in extend_seqs:
        cur_len = int(cur_len) + extra_seq
        cur_seq = cur_len // cp_size + int(cur_len % cp_size > cp_rank)
        q_seqs.append(cur_seq)
        extra_seq = cur_len - cur_seq * cp_size
    bs_idx = [i for i, x in enumerate(q_seqs) if x > 0]
    q_seqs = [q_len for q_len in q_seqs if q_len > 0]
    return q_seqs, bs_idx


def nsa_cp_round_robin_split_q_seqs(
    extend_seqs_cpu, extend_seqs, cp_size=None, rank=None
) -> Tuple[List, torch.Tensor, List, torch.Tensor]:
    _validate_extend_seqs(extend_seqs)
    cp_size, cp_rank = _resolve_cp_size_and_rank(cp_size, rank)
    ret_q_lens_cpu, bs_idx_cpu = _split_cpu(extend_seqs_cpu, cp_size, cp_rank)

    if extend_seqs.device.type in ("cpu", "meta"):
        # Mirror the host split; Triton cannot launch on CPU tensors.
        lengths, ids = _split_cpu(extend_seqs.tolist(), cp_size, cp_rank)
        return (
            ret_q_lens_cpu,
            extend_seqs.new_tensor(lengths),
            bs_idx_cpu,
            extend_seqs.new_tensor(ids, dtype=torch.int32),
        )

    ret_q_lens = torch.empty(
        (len(bs_idx_cpu),), device=extend_seqs.device, dtype=extend_seqs.dtype
    )
    bs_idx = torch.empty(
        (len(bs_idx_cpu),), device=extend_seqs.device, dtype=torch.int32
    )
    stride = 1 if extend_seqs.is_contiguous() else extend_seqs.stride(0)
    nsa_cp_round_robin_split_q_seqs_kernel[(1,)](
        extend_seqs,
        ret_q_lens,
        bs_idx,
        len(extend_seqs),
        stride,
        cp_size,
        cp_rank,
    )
    return ret_q_lens_cpu, ret_q_lens, bs_idx_cpu, bs_idx


__all__ = ["nsa_cp_round_robin_split_q_seqs"]

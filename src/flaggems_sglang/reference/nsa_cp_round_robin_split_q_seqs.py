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

"""Count the tokens assigned to each rank without using Triton."""

from typing import List, Tuple

import torch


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
    return int(cp_size), int(rank)


def _split(lengths, cp_size, rank):
    counts, indices = [], []
    start = 0
    for i, length in enumerate(lengths):
        length = int(length)
        first = (rank - start) % cp_size
        count = len(range(first, length, cp_size))
        if count:
            counts.append(count)
            indices.append(i)
        start += length
    return counts, indices


def reference(
    extend_seqs_cpu, extend_seqs, cp_size=None, rank=None
) -> Tuple[List, torch.Tensor, List, torch.Tensor]:
    cp_size, rank = _resolve_cp_size_and_rank(cp_size, rank)
    host_lens, host_ids = _split(extend_seqs_cpu, cp_size, rank)
    lengths, ids = _split(extend_seqs.tolist(), cp_size, rank)
    return (
        host_lens,
        extend_seqs.new_tensor(lengths),
        host_ids,
        extend_seqs.new_tensor(ids, dtype=torch.int32),
    )

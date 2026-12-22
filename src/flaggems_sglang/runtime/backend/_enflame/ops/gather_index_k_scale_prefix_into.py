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


"""Frozen SGLang row-major index-pool Triton implementation."""

import torch
import triton
import triton.language as tl

INDEX_HEAD_DIM = 128
_MAX_GRID_X = 65535


def gather_index_k_scale_prefix_into(
    pool,
    buf: torch.Tensor,
    page_indices: torch.Tensor,
    seq_len: int,
    k_out: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    if seq_len == 0:
        return
    # Contiguity is silent-corruption territory; the rest of the shape/dtype
    # checks are upstream guarantees.
    assert buf.is_contiguous()
    assert page_indices.is_contiguous()
    assert k_out.is_contiguous()
    assert scale_out.is_contiguous()

    slots_per_page = pool.slots_per_page
    _gather_index_k_scale_prefix_into_kernel[(min(seq_len, _MAX_GRID_X),)](
        buf.view(torch.int8),
        buf.view(torch.float32),
        page_indices,
        k_out.view(torch.int8),
        scale_out,
        seq_len,
        SLOTS_PER_PAGE=slots_per_page,
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        HEAD_DIM=INDEX_HEAD_DIM,
        S_OFFSET_NBYTES_IN_PAGE=slots_per_page * INDEX_HEAD_DIM,
        BLOCK_D=triton.next_power_of_2(INDEX_HEAD_DIM),
    )


@triton.jit
def _gather_index_k_scale_prefix_into_kernel(
    buf_ptr,
    buf_fp32_ptr,
    page_indices_ptr,
    k_out_ptr,
    scale_out_ptr,
    num_tokens,
    SLOTS_PER_PAGE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM
    for token_id in tl.range(pid, num_tokens, num_progs):
        page_idx = token_id // SLOTS_PER_PAGE
        token_offset_in_page = token_id % SLOTS_PER_PAGE
        page = tl.load(page_indices_ptr + page_idx).to(tl.int64)

        src_k_offsets = (
            page * BUF_NUMEL_PER_PAGE + token_offset_in_page * HEAD_DIM + offs
        )
        dst_k_offsets = token_id * HEAD_DIM + offs
        k = tl.load(buf_ptr + src_k_offsets, mask=mask)
        tl.store(k_out_ptr + dst_k_offsets, k, mask=mask)

        src_s_offset = (
            page * BUF_NUMEL_PER_PAGE // 4
            + S_OFFSET_NBYTES_IN_PAGE // 4
            + token_offset_in_page
        )
        scale = tl.load(buf_fp32_ptr + src_s_offset)
        tl.store(scale_out_ptr + token_id, scale)


__all__ = ["gather_index_k_scale_prefix_into"]

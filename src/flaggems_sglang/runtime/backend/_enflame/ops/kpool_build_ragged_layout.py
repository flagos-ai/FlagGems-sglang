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

"""Device baseline from SGLang's NSA/K-pool layout implementation.

Source: sglang==0.5.12+das.dtk2604.torch2100.2609151956.g71a95a45af9b,
srt/layers/attention/nsa/kpool/kernels.py.
Wrapper, kernel, decorators and launch parameters retain the upstream logic.
"""

import torch
import triton
import triton.language as tl


def kpool_build_ragged_layout(
    full_page_table: torch.Tensor,
    cu_pages_excl: torch.Tensor,
    ragged_pool_pages: torch.Tensor,
    cu_q_len_excl: torch.Tensor,
    ragged_q_len: torch.Tensor,
    pooled_seq_lens_expanded: torch.Tensor,
    slots_per_page: int,
    total_pool_pages: int,
    total_q: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse the ragged-topk layout build: gather padded page-table rows into
    a flat ``concat_page_table`` and broadcast per-batch K offsets to
    per-q ``q_ks`` / ``q_ke``.

    Replaces ~8 small torch ops (cumsum / arange / repeat_interleave /
    index_select / add) with a single kernel; the prefix sums come from
    the CPU planner via the existing i32 H2D channel so no GPU cumsum is
    needed.
    """
    device = full_page_table.device
    n_rag = cu_pages_excl.shape[0]
    concat_page_table = torch.empty(
        (total_pool_pages,), dtype=full_page_table.dtype, device=device
    )
    q_ks = torch.empty((total_q,), dtype=torch.int32, device=device)
    q_ke = torch.empty((total_q,), dtype=torch.int32, device=device)
    if n_rag == 0:
        return concat_page_table, q_ks, q_ke

    max_pool_pages = full_page_table.shape[1]
    _kpool_build_ragged_layout_kernel[(n_rag,)](
        full_page_table,
        cu_pages_excl,
        ragged_pool_pages,
        cu_q_len_excl,
        ragged_q_len,
        pooled_seq_lens_expanded,
        concat_page_table,
        q_ks,
        q_ke,
        max_pool_pages,
        slots_per_page,
        BLOCK_PAGE=128,
        BLOCK_Q=128,
    )
    return concat_page_table, q_ks, q_ke


@triton.jit(
    do_not_specialize=["MAX_POOL_PAGES"],
    do_not_specialize_on_alignment=[
        "cu_pages_excl_ptr",
        "ragged_pool_pages_ptr",
        "cu_q_len_excl_ptr",
        "ragged_q_len_ptr",
        "pooled_seq_lens_ptr",
    ],
)
def _kpool_build_ragged_layout_kernel(
    full_page_table_ptr,
    cu_pages_excl_ptr,
    ragged_pool_pages_ptr,
    cu_q_len_excl_ptr,
    ragged_q_len_ptr,
    pooled_seq_lens_ptr,
    concat_page_table_ptr,
    q_ks_ptr,
    q_ke_ptr,
    MAX_POOL_PAGES,
    SLOTS_PER_PAGE: tl.constexpr,
    BLOCK_PAGE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    k = tl.program_id(0)
    page_start = tl.load(cu_pages_excl_ptr + k)
    n_pages = tl.load(ragged_pool_pages_ptr + k)
    q_start = tl.load(cu_q_len_excl_ptr + k)
    q_count = tl.load(ragged_q_len_ptr + k)
    ks_val = page_start * SLOTS_PER_PAGE

    for p_off in tl.range(
        0, BLOCK_PAGE * tl.cdiv(n_pages, BLOCK_PAGE), BLOCK_PAGE
    ):
        p_offs = p_off + tl.arange(0, BLOCK_PAGE)
        p_mask = p_offs < n_pages
        pages = tl.load(
            full_page_table_ptr + k * MAX_POOL_PAGES + p_offs,
            mask=p_mask,
            other=0,
        )
        tl.store(
            concat_page_table_ptr + page_start + p_offs, pages, mask=p_mask
        )

    for q_off in tl.range(0, BLOCK_Q * tl.cdiv(q_count, BLOCK_Q), BLOCK_Q):
        q_offs = q_off + tl.arange(0, BLOCK_Q)
        q_mask = q_offs < q_count
        plen = tl.load(
            pooled_seq_lens_ptr + q_start + q_offs, mask=q_mask, other=0
        )
        tl.store(
            q_ks_ptr + q_start + q_offs,
            tl.full([BLOCK_Q], ks_val, tl.int32),
            mask=q_mask,
        )
        tl.store(q_ke_ptr + q_start + q_offs, ks_val + plen, mask=q_mask)


__all__ = ["kpool_build_ragged_layout"]

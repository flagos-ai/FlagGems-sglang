// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

template <typename T>
struct VectorMemref {
  T *allocated, *aligned;
  int64_t offset, sizes[1], strides[1];
};

struct PackCtx {
  __ubuf__ int32_t *starts, *tails, *seqlens, *pool_seqlens;
  __ubuf__ int64_t *write_locs;
  const __gm__ int32_t *page_table;
  int64_t row_stride;
  int32_t max_col, max_pools, num_draft;
};

#define CLAMP_COL(col, hi) ((col) < 0 ? 0 : ((col) > (hi) ? (hi) : (col)))
#define UPTR(mem) ((mem)->aligned + (mem)->offset)

template <int UNROLL, bool HAS_PER_Q>
[aicore] __attribute__((always_inline)) static inline void pack_chunk(
    const PackCtx &ctx, int32_t row_base) {
  int32_t starts[UNROLL], base_pools[UNROLL], pages[UNROLL], first_raws[UNROLL];
  const __gm__ int32_t *table =
      ctx.page_table + (int64_t)row_base * ctx.row_stride;
#pragma unroll
  for (int idx = 0; idx < UNROLL; ++idx) {
    starts[idx] = ctx.starts[row_base + idx];
    base_pools[idx] = starts[idx] >> 2;
    pages[idx] = base_pools[idx] >> 4;
    first_raws[idx] = table[(int64_t)idx * ctx.row_stride +
                            CLAMP_COL(pages[idx] << 2, ctx.max_col)];
  }
#pragma unroll
  for (int idx = 0; idx < UNROLL; ++idx) {
    ctx.tails[row_base + idx] = base_pools[idx] << 2;
  }
  if (HAS_PER_Q) {
    for (int32_t draft = 0; draft < ctx.num_draft; ++draft) {
#pragma unroll
      for (int idx = 0; idx < UNROLL; ++idx) {
        int32_t seqlen = starts[idx] + draft + 1;
        int32_t q_idx = (row_base + idx) * ctx.num_draft + draft;
        ctx.seqlens[q_idx] = seqlen;
        ctx.pool_seqlens[q_idx] = seqlen >> 2;
      }
    }
  }
#pragma unroll
  for (int idx = 0; idx < UNROLL; ++idx) {
    int32_t row = row_base + idx;
    int32_t base_pool = base_pools[idx];
    int32_t first_page = pages[idx];
    int64_t first_phys = (int64_t)(first_raws[idx] >> 2) << 4;
    int64_t first_loc = first_phys + (base_pool & 15);
    if (!HAS_PER_Q || ctx.max_pools == 1) {
      ctx.write_locs[row] = first_loc;
      continue;
    }
    int32_t last_page = (base_pool + ctx.max_pools - 1) >> 4;
    int32_t loc_base = row * ctx.max_pools;
    if (last_page == first_page) {
      for (int32_t pool = 0; pool < ctx.max_pools; ++pool) {
        ctx.write_locs[loc_base + pool] = first_loc + pool;
      }
      continue;
    }
    const __gm__ int32_t *row_tbl = table + (int64_t)idx * ctx.row_stride;
    int64_t second_phys =
        (int64_t)(row_tbl[CLAMP_COL(last_page << 2, ctx.max_col)] >> 2) << 4;
    for (int32_t pool = 0; pool < ctx.max_pools; ++pool) {
      int32_t pool_id = base_pool + pool;
      ctx.write_locs[loc_base + pool] =
          (((pool_id >> 4) == first_page) ? first_phys : second_phys) +
          (pool_id & 15);
    }
  }
}

template <bool HAS_PER_Q>
[aicore] __attribute__((always_inline)) static inline void run_pack(
    __ubuf__ int32_t *starts, __ubuf__ int64_t *packed, __ubuf__ int32_t *tails,
    __ubuf__ int64_t *locs, __ubuf__ int32_t *seqs, __ubuf__ int32_t *pseqs) {
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  uint64_t shape = (uint64_t)packed[2];
  uint64_t meta = (uint64_t)packed[3];
  int32_t valid_rows = (int32_t)(uint32_t)(shape >> 32);
  int32_t row = 0;
  auto *table = reinterpret_cast<const __gm__ int32_t *>((uint64_t)packed[0]);
  PackCtx ctx{starts,
              tails,
              seqs,
              pseqs,
              locs,
              table,
              packed[1],
              (int32_t)(uint32_t)shape,
              (int32_t)(meta & 0xFFFFULL),
              (int32_t)(meta >> 16)};
  constexpr int U1 = HAS_PER_Q ? 4 : 8;
  constexpr int U2 = HAS_PER_Q ? 2 : 4;
  for (; row + U1 - 1 < valid_rows; row += U1) {
    pack_chunk<U1, HAS_PER_Q>(ctx, row);
  }
  for (; row + U2 - 1 < valid_rows; row += U2) {
    pack_chunk<U2, HAS_PER_Q>(ctx, row);
  }
  for (; row < valid_rows; ++row) {
    pack_chunk<1, HAS_PER_Q>(ctx, row);
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

using VM32 = VectorMemref<__ubuf__ int32_t> *;
using VM64 = VectorMemref<__ubuf__ int64_t> *;

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_kpool_decode_pack(VM32 start_m, VM64 param_m, VM32 tail_m,
                               VM64 loc_m) {
  run_pack<false>(UPTR(start_m), UPTR(param_m), UPTR(tail_m), UPTR(loc_m),
                  nullptr, nullptr);
}

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_kpool_verify_pack(VM32 start_m, VM64 param_m, VM32 tail_m,
                               VM64 loc_m, VM32 seq_m, VM32 pseq_m) {
  run_pack<true>(UPTR(start_m), UPTR(param_m), UPTR(tail_m), UPTR(loc_m),
                 UPTR(seq_m), UPTR(pseq_m));
}

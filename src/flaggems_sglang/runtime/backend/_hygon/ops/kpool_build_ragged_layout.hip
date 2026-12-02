// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Device fragments shared by v1 and v2; the public operator stays in the .py file.
#define GM __attribute__((address_space(1)))

__device__ int KPoolOwner(GM const int *row_offsets, int row_count, int output_index) {
  int lower = 1, upper = row_count;
  while (lower < upper) {
    const int middle = (lower + upper) >> 1;
    if (row_offsets[middle] <= output_index)
      lower = middle + 1;
    else
      upper = middle;
  }
  return lower - 1;
}

template <typename Page>
__device__ void KPoolBody(GM const Page *page_table, GM const int *page_offsets,
                         GM const int *query_offsets, GM const int *pooled_lengths,
                         GM Page *concat_pages, GM int *key_starts, GM int *key_ends,
                         int row_count, int table_width, int total_pages,
                         int total_queries, int slots_per_page) {
  const int output_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (output_index < total_pages) {
    // One row has prefix zero; width=1 and total_pages=row_count imply one page per row.
    if (row_count == 1 || (table_width == 1 && total_pages == row_count)) {
      concat_pages[output_index] = page_table[output_index];
    } else {
      const int row_index = KPoolOwner(page_offsets, row_count, output_index);
      const int page_start = row_index == 0 ? 0 : page_offsets[row_index];
      concat_pages[output_index] =
          page_table[row_index * table_width + output_index - page_start];
    }
  }
  if (output_index < total_queries) {
    int row_index;
    const bool one_page_per_row = table_width == 1 && total_pages == row_count;
    if (row_count == 1) {
      row_index = 0;
    } else if (one_page_per_row && total_queries == row_count &&
               query_offsets[output_index] <= output_index &&
               (output_index + 1 == row_count ||
                query_offsets[output_index + 1] > output_index)) {
      row_index = output_index;
    } else {
      row_index = KPoolOwner(query_offsets, row_count, output_index);
    }
    const int key_start = one_page_per_row
                              ? row_index * slots_per_page
                              : (row_index == 0 ? 0 : page_offsets[row_index] * slots_per_page);
    key_starts[output_index] = key_start;
    key_ends[output_index] = key_start + pooled_lengths[output_index];
  }
}

__device__ void KPoolI32(GM const int *page_table, GM const int *page_offsets,
                       GM const int *query_offsets, GM const int *pooled_lengths,
                       GM int *concat_pages, GM int *key_starts, GM int *key_ends,
                       int row_count, int table_width, int total_pages,
                       int total_queries, int slots_per_page) {
  KPoolBody(page_table, page_offsets, query_offsets, pooled_lengths, concat_pages,
            key_starts, key_ends, row_count, table_width, total_pages, total_queries,
            slots_per_page);
}

__device__ void KPoolI64(GM const long long *page_table, GM const int *page_offsets,
                       GM const int *query_offsets, GM const int *pooled_lengths,
                       GM long long *concat_pages, GM int *key_starts, GM int *key_ends,
                       int row_count, int table_width, int total_pages,
                       int total_queries, int slots_per_page) {
  KPoolBody(page_table, page_offsets, query_offsets, pooled_lengths, concat_pages,
            key_starts, key_ends, row_count, table_width, total_pages, total_queries,
            slots_per_page);
}

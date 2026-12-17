// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#define GM __attribute__((address_space(1)))

template <typename IndexType, typename LengthType>
__device__ __attribute__((always_inline)) void DecodeBody(
    GM const int* req_to_token, GM const IndexType* req_indices,
    GM const LengthType* seq_lens, GM int* page_table, GM int* real_page_table,
    int request_stride, int page_stride, int real_page_stride,
    int page_width, int real_page_width, int page_size, int block_size) {
  const int tiles_per_row =
      ((page_width > real_page_width ? page_width : real_page_width) +
       block_size - 1) / block_size;
  const int row_index = (blockIdx.x - 1) / tiles_per_row;
  const int tile_index = (blockIdx.x - 1) % tiles_per_row;
  const long long request_index = req_indices[row_index];
  const long long sequence_length = seq_lens[row_index];
  const int tile_start = tile_index * block_size;
  // The host only routes page tables whose width is not a multiple of 4 here,
  // so 128-bit vector accesses never apply and every access is scalar.
  for (int element_offset = threadIdx.x; element_offset < block_size;
       element_offset += blockDim.x) {
    const int column = tile_start + element_offset;
    if (column < page_width) {
      const int token_slot = column < sequence_length
          ? req_to_token[request_index * request_stride + column] : 0;
      page_table[(long long)row_index * page_stride + column] = token_slot;
      if (real_page_width && column % page_size == 0)
        real_page_table[(long long)row_index * real_page_stride +
                        column / page_size] = token_slot / page_size;
    }
    if (column >= (page_width + page_size - 1) / page_size &&
        column < real_page_width)
      real_page_table[(long long)row_index * real_page_stride + column] = 0;
  }
}

#define DECODE(NAME, INDEX_TYPE, LENGTH_TYPE)                                 \
  __device__ __attribute__((always_inline)) void NAME(                         \
      GM const int* req_to_token, GM const INDEX_TYPE* req_indices,             \
      GM const LENGTH_TYPE* seq_lens, GM int* page_table,                       \
      GM int* real_page_table, int request_stride, int page_stride,            \
      int real_page_stride, int page_width, int real_page_width,               \
      int page_size, int block_size) {                                        \
    DecodeBody(req_to_token, req_indices, seq_lens, page_table,                \
               real_page_table, request_stride, page_stride,                  \
               real_page_stride, page_width, real_page_width,                 \
               page_size, block_size);                                       \
  }
DECODE(Decode32x32, int, int)
DECODE(Decode32x64, int, long long)
DECODE(Decode64x32, long long, int)
DECODE(Decode64x64, long long, long long)

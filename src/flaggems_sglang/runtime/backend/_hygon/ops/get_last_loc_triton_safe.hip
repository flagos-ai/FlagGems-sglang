// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#define GM __attribute__((address_space(1)))

template <typename RequestIndex, typename PrefixLength>
__device__ __attribute__((always_inline)) void LastLocBody(
    GM const int* req_to_token, GM const RequestIndex* request_indices,
    GM const PrefixLength* prefix_lengths, GM PrefixLength* output,
    int num_requests, int row_stride, int block_size, bool narrow_address) {
  const int request_offset = blockIdx.x * block_size + threadIdx.x;
  if (request_offset >= num_requests) return;
  const RequestIndex request_index = request_indices[request_offset];
  const PrefixLength prefix_length = prefix_lengths[request_offset];
  long long token_offset;
  if (narrow_address) {
    const int row_index = (int)request_index;
    const int prefix_count = (int)prefix_length;
    token_offset = prefix_length > 0 ? row_index * row_stride + prefix_count - 1 : 0;
  } else {
    token_offset = prefix_length > 0 ? (long long)request_index * row_stride + prefix_length - 1 : 0;
  }
  const int token_location = req_to_token[token_offset];
  output[request_offset] = (PrefixLength)(prefix_length > 0 ? token_location : -1);
}

#define LAST_LOC(NAME, INDEX_TYPE, PREFIX_TYPE) \
__device__ __attribute__((always_inline)) void NAME( \
    GM const int* req_to_token, GM const INDEX_TYPE* request_indices, \
    GM const PREFIX_TYPE* prefix_lengths, GM PREFIX_TYPE* output, \
    int num_requests, int row_stride, int block_size, bool narrow_address) { \
  LastLocBody(req_to_token, request_indices, prefix_lengths, output, \
              num_requests, row_stride, block_size, narrow_address); }
LAST_LOC(LastLoc32x32, int, int)
LAST_LOC(LastLoc32x64, int, long long)
LAST_LOC(LastLoc64x32, long long, int)
LAST_LOC(LastLoc64x64, long long, long long)

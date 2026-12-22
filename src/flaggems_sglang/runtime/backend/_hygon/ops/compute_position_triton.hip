// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#define GM __attribute__((address_space(1)))

__device__ void EmitRows32(GM const int *prefix_lengths,
                           GM const int *extend_lengths,
                           GM long long *positions,
                           GM const int *start_offsets,
                           int prefix_stride, int length_stride,
                           bool has_prefix) {
  const int request_idx = blockIdx.x;
  const int request_start = start_offsets[request_idx];
  const unsigned int request_length =
      extend_lengths[request_idx * length_stride];
  const long long prefix_length =
      has_prefix ? (long long)prefix_lengths[request_idx * prefix_stride] : 0;
  for (unsigned int token_offset = threadIdx.x; token_offset < request_length;
       token_offset += blockDim.x)
    positions[request_start + token_offset] = prefix_length + token_offset;
}

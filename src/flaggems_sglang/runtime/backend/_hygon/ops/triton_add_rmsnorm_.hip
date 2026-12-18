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

#include <hip/hip_runtime.h>

#define GLOBAL_MEMORY __attribute__((address_space(1)))
using BFloat16Vector = unsigned short __attribute__((ext_vector_type(8)));

constexpr int WAVE_SIZE = 64;
constexpr int VECTOR_SIZE = 8;
constexpr int COLUMNS_PER_WAVE = WAVE_SIZE * VECTOR_SIZE;

__device__ float bfloat16_to_float(unsigned short value) {
    return __uint_as_float(static_cast<unsigned>(value) << 16);
}

__device__ unsigned short float_to_bfloat16(float value) {
    const unsigned bits = __float_as_uint(value);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

template <int max_hidden_size>
static __device__ __attribute__((always_inline)) void rms_wave_body(
    GLOBAL_MEMORY unsigned short* input,
    GLOBAL_MEMORY unsigned short* residual,
    GLOBAL_MEMORY const unsigned short* weight,
    int row_count,
    int hidden_size,
    float eps) {
    const int lane = threadIdx.x % WAVE_SIZE;
    const int row_index =
        blockIdx.x * (blockDim.x / WAVE_SIZE) + threadIdx.x / WAVE_SIZE;
    if (row_index >= row_count) {
        return;
    }
    const int row_offset = row_index * hidden_size;
    float residual_sums[max_hidden_size / WAVE_SIZE];
    float sum_of_squares = 0;
    #pragma unroll
    for (int tile_index = 0; tile_index < max_hidden_size / COLUMNS_PER_WAVE; ++tile_index) {
        if (tile_index * COLUMNS_PER_WAVE >= hidden_size) {
            break;
        }
        const int column_offset = tile_index * COLUMNS_PER_WAVE + lane * VECTOR_SIZE;
        const int element_offset = row_offset + column_offset;
        const auto input_values = *reinterpret_cast<GLOBAL_MEMORY BFloat16Vector*>(input + element_offset);
        const auto residual_values = *reinterpret_cast<GLOBAL_MEMORY BFloat16Vector*>(residual + element_offset);
        #pragma unroll
        for (int vector_index = 0; vector_index < VECTOR_SIZE; ++vector_index) {
            const float residual_sum =
                bfloat16_to_float(input_values[vector_index]) +
                bfloat16_to_float(residual_values[vector_index]);
            residual_sums[tile_index * VECTOR_SIZE + vector_index] = residual_sum;
            sum_of_squares += residual_sum * residual_sum;
        }
    }
    #pragma unroll
    for (int lane_distance = WAVE_SIZE / 2; lane_distance > 0; lane_distance >>= 1) {
        sum_of_squares += __shfl_xor(sum_of_squares, lane_distance, WAVE_SIZE);
    }
    const float inverse_rms = rsqrtf(sum_of_squares / hidden_size + eps);
    #pragma unroll
    for (int tile_index = 0; tile_index < max_hidden_size / COLUMNS_PER_WAVE; ++tile_index) {
        if (tile_index * COLUMNS_PER_WAVE >= hidden_size) {
            break;
        }
        const int column_offset = tile_index * COLUMNS_PER_WAVE + lane * VECTOR_SIZE;
        const int element_offset = row_offset + column_offset;
        const auto weight_values = *reinterpret_cast<GLOBAL_MEMORY const BFloat16Vector*>(weight + column_offset);
        BFloat16Vector output_values;
        BFloat16Vector residual_values;
        #pragma unroll
        for (int vector_index = 0; vector_index < VECTOR_SIZE; ++vector_index) {
            const float residual_sum = residual_sums[tile_index * VECTOR_SIZE + vector_index];
            residual_values[vector_index] = float_to_bfloat16(residual_sum);
            output_values[vector_index] = float_to_bfloat16(
                (residual_sum * inverse_rms) * bfloat16_to_float(weight_values[vector_index]));
        }
        *reinterpret_cast<GLOBAL_MEMORY BFloat16Vector*>(residual + element_offset) = residual_values;
        *reinterpret_cast<GLOBAL_MEMORY BFloat16Vector*>(input + element_offset) = output_values;
    }
}

__device__ void RmsWave(
    GLOBAL_MEMORY unsigned short* input,
    GLOBAL_MEMORY unsigned short* residual,
    GLOBAL_MEMORY const unsigned short* weight,
    int row_count,
    int hidden_size,
    float eps) {
    rms_wave_body<8192>(input, residual, weight, row_count, hidden_size, eps);
}

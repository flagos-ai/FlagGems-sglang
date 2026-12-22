// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#define GM __attribute__((address_space(1)))

template <typename Output>
__device__ void WriteBody(
    GM Output* table, GM const long long* rows,
    GM const unsigned long long* pointers, GM const long long* prefixes,
    GM const long long* sequences, GM const long long* extensions,
    GM const long long* cache, int width, int tile, int uniform_extent) {
    // Keep external Raw memory effects explicit across the inline boundary.
    asm volatile("" ::: "memory");
    const int request = blockIdx.x;
    const long long row = rows[request], prefix = prefixes[request],
                    sequence = sequences[request];
    GM const long long* prefix_data =
        reinterpret_cast<GM const long long*>(pointers[request]);
    long long start = 0;
    if (uniform_extent >= 0)
        start = (long long)request * uniform_extent;
    else {
        const int lane = threadIdx.x % 64;
        for (int previous = lane; previous < request; previous += 64)
            start += extensions[previous];
        for (int step = 32; step > 0; step /= 2)
            start += __shfl_down(start, step, 64);
        start = __shfl(start, 0, 64);
    }
    const int begin = blockIdx.y * tile;
    for (int offset = threadIdx.x; offset < tile; offset += blockDim.x) {
        const int position = begin + offset;
        if (position < sequence)
            table[row * width + position] = (Output)(
                position < prefix ? prefix_data[position]
                                  : cache[start + position - prefix]);
    }
}

__device__ void WriteI32(
    GM int* table, GM const long long* rows,
    GM const unsigned long long* pointers, GM const long long* prefixes,
    GM const long long* sequences, GM const long long* extensions,
    GM const long long* cache, int width, int tile, int uniform_extent) {
    WriteBody(table, rows, pointers, prefixes, sequences, extensions, cache,
              width, tile, uniform_extent);
}

__device__ void WriteI64(
    GM long long* table, GM const long long* rows,
    GM const unsigned long long* pointers, GM const long long* prefixes,
    GM const long long* sequences, GM const long long* extensions,
    GM const long long* cache, int width, int tile, int uniform_extent) {
    WriteBody(table, rows, pointers, prefixes, sequences, extensions, cache,
              width, tile, uniform_extent);
}

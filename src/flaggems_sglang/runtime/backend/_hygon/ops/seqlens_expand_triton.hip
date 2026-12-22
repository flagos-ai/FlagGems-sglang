// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// 256-row (4x Wave64) output-centric expander with 64-bit offsets.
using Offset = unsigned long long;

template <int shift>
__device__ __forceinline__ Offset row_shr(Offset x) {
    constexpr int c = 0x110 + shift;
    unsigned lo = __builtin_amdgcn_update_dpp(0, (unsigned)x, c, 15, 15, true);
    unsigned hi = __builtin_amdgcn_update_dpp(
        0, (unsigned)(x >> 32), c, 15, 15, true);
    return (static_cast<Offset>(hi) << 32) | lo;
}

__device__ __forceinline__ Offset scan16(Offset x) {
    x += row_shr<1>(x);
    x += row_shr<2>(x);
    x += row_shr<4>(x);
    return x + row_shr<8>(x);
}

extern "C" __device__ void expand_tile(
    const int* qo, const int* kv, int* out, int row0, int n,
    long long tile_start, long long tile_len, long long capacity) {
    static_assert(warpSize == 64, "seqlens_expand_triton_v1 requires wave64");
    __shared__ Offset s_ends[256], s_qwarp[4], s_cwarp[4];
    __shared__ int s_endkv[256];

    const unsigned tid = threadIdx.x, lane = tid & 63, wid = tid >> 6;
    int q = 0, end = 0;
    if (static_cast<unsigned>(row0) + tid < static_cast<unsigned>(n)) {
        q = qo[row0 + tid];
        end = kv[row0 + tid];
    }

    // 1. Scan [0, row0) across 256 threads only when row0 > 0.
    Offset wsum = 0;
    if (row0 > 0) {
        Offset tsum = 0;
        if ((reinterpret_cast<unsigned long long>(qo) & 15) == 0) {
            const int4* vecs = reinterpret_cast<const int4*>(qo);
            const unsigned nvec = static_cast<unsigned>(row0) >> 2;
            #pragma unroll 4
            for (unsigned i = tid; i < nvec; i += 256) {
                int4 v = vecs[i];
                // Nonnegative int32 pairs fit in uint32 without overflow.
                unsigned xy = static_cast<unsigned>(v.x) + v.y;
                unsigned zw = static_cast<unsigned>(v.z) + v.w;
                tsum += static_cast<Offset>(xy) + zw;
            }
        } else {
            for (unsigned i = tid; i < static_cast<unsigned>(row0); i += 256)
                tsum += qo[i];
        }
        Offset c16 = scan16(tsum);
        wsum = __shfl(c16, 15) + __shfl(c16, 31)
             + __shfl(c16, 47) + __shfl(c16, 63);
    }

    // 2. Block-wide inclusive scan of q and reduction of carry.
    Offset qscan = scan16(static_cast<Offset>(q));
    Offset q0 = __shfl(qscan, 15), q1 = __shfl(qscan, 31);
    Offset q2 = __shfl(qscan, 47);
    if (lane >= 16) qscan += q0;
    if (lane >= 32) qscan += q1;
    if (lane >= 48) qscan += q2;
    if (lane == 63) {
        s_qwarp[wid] = qscan;
        s_cwarp[wid] = wsum;
    }
    __syncthreads();

    Offset woff = 0, group_total = 0, carry = 0;
    #pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
        Offset sw = s_qwarp[w];
        if (w < wid) woff += sw;
        group_total += sw;
        carry += s_cwarp[w];
    }
    s_ends[tid] = qscan + woff;
    s_endkv[tid] = max(end, 0);
    __syncthreads();

    // 3. Output-centric 256-wide coalesced writes.
    const Offset cap = static_cast<Offset>(capacity);
    const Offset valid = min(group_total, cap > carry ? cap - carry : 0ULL);
    const Offset t_begin = static_cast<Offset>(tile_start);
    if (t_begin >= valid) return;
    const Offset t_end = min(t_begin + static_cast<Offset>(tile_len), valid);

    for (Offset pos = t_begin + tid; pos < t_end; pos += 256) {
        unsigned r = 0;
        #pragma unroll
        for (unsigned step = 128; step > 0; step >>= 1)
            if (pos >= s_ends[r + step - 1]) r += step;
        // Avoids INT_MAX overflow and negative-KV int32 underflow.
        const int val = s_endkv[r] - static_cast<int>(s_ends[r] - 1 - pos);
        out[carry + pos] = val > 0 ? val : 0;
    }
}

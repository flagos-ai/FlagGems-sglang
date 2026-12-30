// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

template <typename T>
using Global = T __attribute__((address_space(1))) *;
using Ptr = Global<void>;
using I64 = long long;
using U64 = unsigned long long;

struct Field {
    Ptr data;
    int bytes;

    __device__ __forceinline__ I64 read(I64 i) const {
        if (bytes == 8)
            return static_cast<Global<I64>>(data)[i];
        return static_cast<Global<int>>(data)[i];
    }

    __device__ __forceinline__ void write(unsigned i, I64 value) const {
        if (bytes == 8)
            static_cast<Global<I64>>(data)[i] = value;
        else
            static_cast<Global<int>>(data)[i] = static_cast<int>(value);
    }
};

struct Plan {
    Field req, start, tail, loc;

    __device__ __forceinline__ void metadata(unsigned i, I64 request,
                                             int ws, int aligned) const {
        req.write(i, request);
        start.write(i, ws);
        tail.write(i, aligned);
    }
};

// HCU's reciprocal estimate alone loses precision near int32 boundaries.
// One Newton step squares the estimate's relative error.
__device__ __forceinline__ double reciprocal(double d) {
    const double a = __builtin_amdgcn_rcp(d);
    return __builtin_fma(a, __builtin_fma(-d, a, 1.0), a);
}

__device__ void KPoolDecode(
    Ptr starts, int ws_bytes, Ptr requests, int req_bytes,
    Ptr pages, int page_bytes,
    Ptr r0, int rb0, Ptr w0, int wb0, Ptr t0, int tb0, Ptr l0, int lb0,
    Ptr r1, int rb1, Ptr w1, int wb1, Ptr t1, int tb1, Ptr l1, int lb1,
    Ptr r2, int rb2, Ptr w2, int wb2, Ptr t2, int tb2, Ptr l2, int lb2,
    Ptr r3, int rb3, Ptr w3, int wb3, Ptr t3, int tb3, Ptr l3, int lb3,
    I64 row_stride, int bs, int pool, int slots, int fourth) {
    // A compiler constraint keeps uniform plan pointers in SGPRs early.
    // It emits no wait and does not assume a particular memory layout.
    asm volatile("" : : "s"(r0), "s"(r1), "s"(r2), "s"(r3), "s"(row_stride));
    const unsigned dst = blockIdx.x * 64u + threadIdx.x;
    // Inactive lanes read the last valid request and never store.
    const unsigned row = dst < unsigned(bs) ? dst : unsigned(bs) - 1;

    const int ws = static_cast<int>(Field{starts, ws_bytes}.read(row));
    const I64 req = Field{requests, req_bytes}.read(row);
    // Group the two independent input loads before computing the page.
    __builtin_amdgcn_sched_barrier(0);
    // Bias by half a unit: for positive integer d the exact quotient is
    // at least 0.5/d away from truncating to the wrong integer.
    const double z = double(ws) + __builtin_copysign(0.5, double(ws));
    const double inv_pool = reciprocal(double(pool));
    const double inv_span = inv_pool * reciprocal(double(slots));
    const int group = int(z * inv_span);
    const I64 page = Field{pages, page_bytes}.read(row * row_stride + group);
    const int block = int(z * inv_pool);
    const int tail = block * pool;
    const int within = block - group * slots;

    const Plan a{{r0, rb0}, {w0, wb0}, {t0, tb0}, {l0, lb0}};
    const Plan b{{r1, rb1}, {w1, wb1}, {t1, tb1}, {l1, lb1}};
    const Plan c{{r2, rb2}, {w2, wb2}, {t2, tb2}, {l2, lb2}};
    const Plan d{{r3, rb3}, {w3, wb3}, {t3, tb3}, {l3, lb3}};
    // Start the page lookup before issuing independent plan stores.
    __builtin_amdgcn_sched_barrier(0);
    if (dst >= unsigned(bs))
        return;
    a.metadata(dst, req, ws, tail);
    b.metadata(dst, req, ws, tail);
    c.metadata(dst, req, ws, tail);
    // Keep the nine independent stores ahead of the page-dependent stores.
    __builtin_amdgcn_sched_barrier(0);
    const I64 loc = static_cast<U64>(page) * slots + within;
    a.loc.write(dst, loc);
    b.loc.write(dst, loc);
    c.loc.write(dst, loc);
    if (fourth) {
        d.metadata(dst, req, ws, tail);
        d.loc.write(dst, loc);
    }
}

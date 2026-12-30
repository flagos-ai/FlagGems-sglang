// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Wave64 LDS helper for 16-byte aligned K <= 128 KDA speculative state replay.
#pragma STDC FP_CONTRACT OFF

template <class T, int N> using Vec = T __attribute__((ext_vector_type(N)));
using BF16 = unsigned short;
using FP16 = _Float16;
using F4 = Vec<float, 4>;
using i64 = long long;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(BF16 b) {
    return __builtin_bit_cast(float, static_cast<unsigned int>(b) << 16);
}
__device__ __forceinline__ float to_f32(FP16 h) { return static_cast<float>(h); }
template <class T> __device__ __forceinline__ Vec<T, 4> ld4(const T* p) {
    return *reinterpret_cast<const Vec<T, 4>*>(p);
}
template <int C> __device__ __forceinline__ float dpp_add(float x) {
    const int xi = __builtin_bit_cast(int, x);
    return x + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(xi, C, 15, 15, true));
}
template <int S> __device__ __forceinline__ float swizzle(float x) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, x), 0x1f | (S << 10)));
}
__device__ __forceinline__ float dot4(F4 a, F4 b) {
    const F4 p = a * b;
    return ((p[0] + p[1]) + p[2]) + p[3];
}
template <int Stride, int Rows>
__device__ __forceinline__ void swizzle_rows(float (&dot)[Rows]) {
    float peer[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) peer[r] = swizzle<Stride>(dot[r]);
#pragma unroll
    for (int r = 0; r < Rows; ++r) dot[r] += peer[r];
}
template <int KCap, int Rows>
__device__ __forceinline__ void apply_rows(F4 (&h)[Rows], F4 key, F4 dec,
                                           const float (&val)[Rows], float b) {
    float dot[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { h[r] *= dec; dot[r] = dot4(h[r], key); }
    if constexpr (KCap == 128) swizzle_rows<16>(dot);
    if constexpr (KCap >= 64) swizzle_rows<8>(dot);
    swizzle_rows<4>(dot);
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        h[r] = h[r] + key * ((val[r] - dpp_add<0xb1>(dpp_add<0x4e>(dot[r]))) * b);
}

struct LdsArgs {
    float *src, *trk;
    const unsigned char *rv, *rk;
    const float *gate, *beta;
    int key_dim, value_dim, rem_v, split_steps, total_steps, has_snap, norm;
};

// Double-buffer 8-step chunks in registers while folding the current LDS chunk.
template <int KCap, int Rows, int Warps, class RawV, class RawK, bool Exact>
__device__ __forceinline__ void replay_lds(LdsArgs a) {
    constexpr int Lanes = KCap / 4, TileRows = ((Warps * 64) / Lanes) * Rows;
    constexpr int Chunk = 8, VPL = TileRows > Lanes ? TileRows / Lanes : 1;
    constexpr F4 kZero4 = {0.0f, 0.0f, 0.0f, 0.0f};
    const int tid = static_cast<int>(threadIdx.x), grp = tid / Lanes;
    const int lane = tid % Lanes, row0 = grp * Rows, col = lane * 4;
    const bool k_ok = Exact || (col < a.key_dim);
    const int col_s = Exact ? col : (k_ok ? col : 0);
    const i64 ks = Exact ? KCap : a.key_dim, vs = a.value_dim;
    alignas(16) __shared__ float s_key[Chunk][KCap], s_dec[Chunk][KCap];
    __shared__ float s_val[Chunk][TileRows];
    const RawK* key_ptr = reinterpret_cast<const RawK*>(a.rk);
    const RawV* val_ptr = reinterpret_cast<const RawV*>(a.rv);
    const float *gate_ptr = a.gate, *beta_ptr = a.beta;
    auto clamp_v = [&](int r) { return (Exact || r < a.rem_v) ? r : 0; };
    auto h_ptr = [&](float* base, int r) {
        return reinterpret_cast<F4*>(base + i64(r) * ks + col_s);
    };
    auto load_chunk = [&](int off, int cnt, Vec<RawK, 4>& rk_o, F4& g_o,
                          RawV (&rv_o)[VPL]) {
        if (grp >= cnt) return;
        const i64 t_idx = off + grp;
        rk_o = ld4<RawK>(key_ptr + t_idx * ks + col_s);
        g_o = ld4<float>(gate_ptr + t_idx * ks + col_s);
#pragma unroll
        for (int j = 0; j < VPL; ++j)
            if (lane + j * Lanes < TileRows)
                rv_o[j] = val_ptr[t_idx * vs + clamp_v(lane + j * Lanes)];
    };
    const int c0 = a.split_steps < Chunk ? a.split_steps : Chunk;
    const float b0 = beta_ptr[0];
    Vec<RawK, 4> rk0 = {};
    F4 g0 = kZero4, h[Rows];
    RawV rv0[VPL] = {};
    load_chunk(0, c0, rk0, g0, rv0);
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        h[r] = __builtin_nontemporal_load(h_ptr(a.src, clamp_v(row0 + r)));
    auto run_seg = [&](int steps, bool preloaded) {
        int cnt = preloaded ? c0 : (steps < Chunk ? steps : Chunk);
        float b_head = preloaded ? b0 : beta_ptr[0];
        Vec<RawK, 4> rk = rk0;
        F4 g = g0;
        RawV rv[VPL];
#pragma unroll
        for (int j = 0; j < VPL; ++j) rv[j] = rv0[j];
        if (!preloaded) load_chunk(0, cnt, rk, g, rv);
        for (int done = 0; done < steps;) {
            if (done > 0) __syncthreads();
            if (grp < cnt) {
                F4 key = k_ok ? F4{to_f32(rk[0]), to_f32(rk[1]),
                                   to_f32(rk[2]), to_f32(rk[3])} : kZero4;
                F4 gg = k_ok ? g : kZero4;
                F4 dec = {exp2f(gg[0] * kLog2E), exp2f(gg[1] * kLog2E),
                          exp2f(gg[2] * kLog2E), exp2f(gg[3] * kLog2E)};
                if (a.norm) {
                    float sq = dot4(key, key);
                    if constexpr (Lanes == 32) sq += swizzle<16>(sq);
                    if constexpr (Lanes >= 16) sq += swizzle<8>(sq);
                    sq += swizzle<4>(sq);
                    sq = dpp_add<0xb1>(dpp_add<0x4e>(sq)) + 1e-6f;
                    key *= __builtin_amdgcn_rsqf(sq);
                }
                *reinterpret_cast<F4*>(&s_key[grp][col]) = key;
                *reinterpret_cast<F4*>(&s_dec[grp][col]) = dec;
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    if (lane + j * Lanes < TileRows)
                        s_val[grp][lane + j * Lanes] = to_f32(rv[j]);
            }
            __syncthreads();
            if constexpr (!Exact)
                if (preloaded && done == 0)
#pragma unroll
                    for (int r = 0; r < Rows; ++r) h[r] = k_ok ? h[r] : kZero4;
            const int rem = steps - (done + cnt), n_cnt = rem < Chunk ? rem : Chunk;
            const float nb_head = n_cnt > 0 ? beta_ptr[cnt] : 0.0f;
            if (n_cnt > 0) load_chunk(cnt, n_cnt, rk, g, rv);
            F4 ka = ld4<float>(&s_key[0][col]), da = ld4<float>(&s_dec[0][col]), kb, db;
            float ba = b_head, vc[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) vc[r] = s_val[0][row0 + r];
            auto step = [&](int nxt, F4& kc, F4& dc, float bc, F4& kn, F4& dn) {
                kn = ld4<float>(&s_key[nxt][col]);
                dn = ld4<float>(&s_dec[nxt][col]);
                apply_rows<KCap, Rows>(h, kc, dc, vc, bc);
                const float bn = beta_ptr[nxt];
#pragma unroll
                for (int r = 0; r < Rows; ++r) vc[r] = s_val[nxt][row0 + r];
                return bn;
            };
            int t = 0;
            for (; t + 2 < cnt; t += 2) {
                const float bb = step(t + 1, ka, da, ba, kb, db);
                ba = step(t + 2, kb, db, bb, ka, da);
            }
            if (t + 1 < cnt) {
                ba = step(t + 1, ka, da, ba, kb, db);
                apply_rows<KCap, Rows>(h, kb, db, vc, ba);
            } else
                apply_rows<KCap, Rows>(h, ka, da, vc, ba);
            done += cnt;
            if (done < steps ||
                (preloaded && a.has_snap && a.total_steps > a.split_steps)) {
                key_ptr += i64(cnt) * ks;
                val_ptr += i64(cnt) * vs;
                gate_ptr += i64(cnt) * ks;
                beta_ptr += cnt;
            }
            cnt = n_cnt;
            b_head = nb_head;
        }
    };
    auto store = [&](float* dst) {
        if (!k_ok) return;
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            if (Exact || row0 + r < a.rem_v)
                __builtin_nontemporal_store(h[r], h_ptr(dst, row0 + r));
    };
    run_seg(a.split_steps, true);
    if (a.has_snap) {
        store(a.trk);
        if (a.total_steps > a.split_steps) {
            __syncthreads();
            run_seg(a.total_steps - a.split_steps, false);
        }
    }
    store(a.src);
}

template <class RV, class RK>
__device__ __forceinline__ void dispatch_lds(LdsArgs a, int k_cap, int mode) {
    if (k_cap == 32) {
        mode == 3 ? replay_lds<32, 4, 1, RV, RK, true>(a)
                  : replay_lds<32, 4, 1, RV, RK, false>(a);
    } else if (k_cap == 64) {
        mode == 1 ? replay_lds<64, 2, 2, RV, RK, true>(a)
                  : (mode == 2 ? replay_lds<64, 2, 2, RV, RK, false>(a)
                               : replay_lds<64, 1, 2, RV, RK, false>(a));
    } else {
        mode == 1 ? replay_lds<128, 2, 4, RV, RK, true>(a)
                  : (mode == 2 ? replay_lds<128, 2, 4, RV, RK, false>(a)
                               : replay_lds<128, 1, 4, RV, RK, false>(a));
    }
}

extern "C" __device__ __attribute__((always_inline)) void KdaLdsTileHelper(
    float* __restrict__ src, float* __restrict__ trk,
    const unsigned char* __restrict__ rv, const unsigned char* __restrict__ rk,
    const float* __restrict__ gate, const float* __restrict__ beta,
    int k_dim, int v_dim, int rem_v, int split_s, int total_s, int has_snap,
    int norm, int k_cap, int mode, int dt_pair) {
    static_assert(warpSize == 64, "KDA v1 LDS helper requires wave64");
    LdsArgs a{src, has_snap ? trk : nullptr, rv, rk, gate, beta, k_dim, v_dim,
              rem_v, split_s, total_s, has_snap, norm};
    if (dt_pair == 0) dispatch_lds<float, float>(a, k_cap, mode);
    else if (dt_pair == 4) dispatch_lds<BF16, BF16>(a, k_cap, mode);
    else if (dt_pair == 8) dispatch_lds<FP16, FP16>(a, k_cap, mode);
    else if (dt_pair == 7) dispatch_lds<FP16, BF16>(a, k_cap, mode);
    else dispatch_lds<BF16, FP16>(a, k_cap, mode);
}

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

#include <stdint.h>

#define PV pipe_barrier(PIPE_V)
#define AIC [aicore] __attribute__((always_inline))
#define SM(m) set_vector_mask(0, m)
#define PTR(x) ((x)->aligned + (x)->offset)

template <typename T>
using UP = __ubuf__ T *;

template <typename T>
struct VectorMemref {
  T *allocated, *aligned;
  int64_t offset, sizes[1], strides[1];
};

template <typename T>
using VM = VectorMemref<__ubuf__ T> *;

template <int W, uint64_t Low, int Rep>
AIC inline void aligned_bf(UP<float> d, UP<float> s) {
  SM(Low);
  vadd(d, s, s + W, Rep, 1, 1, 1, 8, 8, 8);
  vsub(d + W, s, s + W, Rep, 1, 1, 1, 8, 8, 8);
  PV;
}

template <uint64_t High, int Rep>
AIC inline void gathered_bf(
    UP<float> d, UP<float> s, UP<float> p, UP<uint32_t> off) {
  SM(~0ULL);
  vgather(
      reinterpret_cast<UP<uint32_t>>(p),
      off,
      reinterpret_cast<uint64_t>(s),
      8,
      Rep);
  PV;
  SM(~High);
  vadd(d, s, p, Rep, 1, 1, 1, 8, 8, 8);
  SM(High);
  vsub(d, p, s, Rep, 1, 1, 1, 8, 8, 8);
  PV;
}

extern "C" AIC void _mlir_ciface_kpool_init_off768(
    VM<int32_t> bm, VM<uint32_t> om) {
  auto *b = PTR(bm);
  auto *s1 = reinterpret_cast<UP<int32_t>>(PTR(om));
  auto *s2 = s1 + 256;
  auto *s4 = s2 + 256;
  set_mask_norm();
  SM(0x5555555555555555ULL);
  vadds(s1, b, 4, 4, 1, 1, 8, 8);
  SM(0xaaaaaaaaaaaaaaaaULL);
  vadds(s1, b, -4, 4, 1, 1, 8, 8);
  SM(0x3333333333333333ULL);
  vadds(s2, b, 8, 4, 1, 1, 8, 8);
  SM(0xccccccccccccccccULL);
  vadds(s2, b, -8, 4, 1, 1, 8, 8);
  SM(0x0f0f0f0f0f0f0f0fULL);
  vadds(s4, b, 16, 4, 1, 1, 8, 8);
  SM(0xf0f0f0f0f0f0f0f0ULL);
  vadds(s4, b, -16, 4, 1, 1, 8, 8);
  PV;
  set_vector_mask(~0ULL, ~0ULL);
}

template <int G, bool RS>
AIC inline void rq_impl(
    UP<float> src,
    UP<uint32_t> off,
    UP<int8_t> qo,
    UP<float> so,
    UP<float> ws) {
  constexpr int E = G * 128;
  constexpr int R = G * 2;
  auto *a = ws;
  auto *b = ws + E;
  auto *p = ws + 2 * E;
  auto *pk = ws + 3 * E + (E >> 1);
  auto *bf = reinterpret_cast<UP<bfloat16_t>>(ws + 3 * E);
  set_mask_norm();
  SM(~0ULL);
  vconv_f322bf16r(bf, src, R, 1, 1, 4, 8);
  PV;
  vconv_bf162f32(b, bf, R, 1, 1, 8, 4);
  PV;
  gathered_bf<0xaaaaaaaaaaaaaaaaULL, R>(a, b, p, off);
  gathered_bf<0xccccccccccccccccULL, R>(b, a, p, off + 256);
  gathered_bf<0xf0f0f0f0f0f0f0f0ULL, R>(a, b, p, off + 512);
  aligned_bf<8, 0x00ff00ff00ff00ffULL, R>(b, a);
  aligned_bf<16, 0x0000ffff0000ffffULL, R>(a, b);
  aligned_bf<32, 0x00000000ffffffffULL, R>(b, a);
  SM(~0ULL);
  vadd(a, b, b + 64, G, 1, 1, 1, 16, 16, 16);
  vsub(a + 64, b, b + 64, G, 1, 1, 1, 16, 16, 16);
  PV;
  vmuls(b, a, 0.08838834764831845f, R, 1, 1, 8, 8);
  PV;
  vconv_f322bf16r(bf, b, R, 1, 1, 4, 8);
  PV;
  vconv_bf162f32(a, bf, R, 1, 1, 8, 4);
  PV;
  vabs(b, a, R, 1, 1, 8, 8);
  PV;
  vmax(b, b, b + 64, G, 1, 1, 1, 8, 16, 16);
  PV;
  vcmax(pk, b, G, 1, 1, 8, ONLY_VALUE);
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  for (int g = 0; g < G; ++g) {
    float peak = pk[g] < 1e-4f ? 1e-4f : pk[g];
    float sc = peak * (1.0f / 127.0f);
    float inv = 0.0f;
    if constexpr (RS) {
      uint32_t u = 0;
      uint32_t iu = 0;
      __builtin_memcpy(&u, &sc, 4);
      u = (u + 0x7FFFFFu) & 0x7F800000u;
      iu = 0x7F000000u - u;
      __builtin_memcpy(&sc, &u, 4);
      __builtin_memcpy(&inv, &iu, 4);
    } else {
      inv = 1.0f / sc;
    }
    so[g] = sc;
    SM(~0ULL);
    vmuls(b + g * 128, a + g * 128, inv, 2, 1, 1, 8, 8);
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
  PV;
  vmins(b, b, 127.0f, R, 1, 1, 8, 8);
  PV;
  vmaxs(b, b, -127.0f, R, 1, 1, 8, 8);
  PV;
  auto *i32 = reinterpret_cast<UP<int32_t>>(a);
  auto *i16 = reinterpret_cast<UP<int16_t>>(b);
  vconv_f322s32a(i32, b, R, 1, 1, 8, 8);
  PV;
  vconv_s322s16(i16, i32, R, 1, 1, 4, 8);
  PV;
  set_vector_mask(~0ULL, ~0ULL);
  auto *h16 = reinterpret_cast<UP<half>>(a);
  vconv_s162f16(h16, i16, G, 1, 1, 8, 8);
  PV;
  vconv_f162s8z(qo, h16, G, 1, 1, 4, 8);
  PV;
}

template <int P, int G, bool RS>
AIC inline void pool_rq_impl(
    UP<bfloat16_t> kb,
    UP<bfloat16_t> sb,
    UP<float> bias,
    UP<uint32_t> off,
    UP<int8_t> qo,
    UP<float> so,
    UP<float> ws) {
  constexpr int PE = P * 128;
  constexpr int PR = P * 2;
  constexpr int TE = G * PE;
  constexpr int TR = G * PR;
  constexpr int H = P >> 1;
  auto *sf = ws;
  auto *kf = ws + TE;
  auto *tmp = ws + 2 * TE;
  auto *pooled = ws + 2 * TE + (TE >> 1);
  set_mask_norm();
  SM(~0ULL);
  vconv_bf162f32(sf, sb, TR, 1, 1, 8, 4);
  vconv_bf162f32(kf, kb, TR, 1, 1, 8, 4);
  PV;
  for (int g = 0; g < G; ++g) {
    vadd(sf + g * PE, sf + g * PE, bias, PR, 1, 1, 1, 8, 8, 8);
  }
  PV;
  for (int g = 0; g < G; ++g) {
    vmax(
        tmp + g * H * 128,
        sf + g * PE,
        sf + g * PE + H * 128,
        H * 2,
        1,
        1,
        1,
        8,
        8,
        8);
  }
  PV;
  for (int h = H >> 1; h >= 1; h >>= 1) {
    for (int g = 0; g < G; ++g) {
      auto *t = tmp + g * H * 128;
      vmax(t, t, t + h * 128, h * 2, 1, 1, 1, 8, 8, 8);
    }
    PV;
  }
  for (int g = 0; g < G; ++g) {
    for (int r = 0; r < P; ++r) {
      vsub(
          sf + g * PE + r * 128,
          sf + g * PE + r * 128,
          tmp + g * H * 128,
          2,
          1,
          1,
          1,
          8,
          8,
          8);
    }
  }
  PV;
  vexp(sf, sf, TR, 1, 1, 8, 8);
  PV;
  vmul(kf, kf, sf, TR, 1, 1, 1, 8, 8, 8);
  PV;
  for (int h = H; h >= 1; h >>= 1) {
    for (int g = 0; g < G; ++g) {
      auto *kp = kf + g * PE;
      auto *sp = sf + g * PE;
      vadd(kp, kp, kp + h * 128, h * 2, 1, 1, 1, 8, 8, 8);
      vadd(sp, sp, sp + h * 128, h * 2, 1, 1, 1, 8, 8, 8);
    }
    PV;
  }
  for (int g = 0; g < G; ++g) {
    vdiv(pooled + g * 128, kf + g * PE, sf + g * PE, 2, 1, 1, 1, 8, 8, 8);
  }
  PV;
  rq_impl<G, RS>(pooled, off, qo, so, ws);
}

#define DEF_RQ(N, R)                                                     \
  extern "C" AIC void _mlir_ciface_##N(                                  \
      VM<float> i,                                                       \
      VM<uint32_t> o,                                                    \
      VM<uint8_t> q,                                                     \
      VM<float> s,                                                       \
      VM<float> w) {                                                     \
    rq_impl<1, R>(                                                       \
        PTR(i),                                                          \
        PTR(o),                                                          \
        reinterpret_cast<UP<int8_t>>(PTR(q)),                            \
        PTR(s),                                                          \
        PTR(w));                                                         \
  }

#define DEF_P(N, P, G, R)                                                \
  extern "C" AIC void _mlir_ciface_##N(                                  \
      VM<bfloat16_t> k,                                                  \
      VM<bfloat16_t> sc,                                                 \
      VM<float> b,                                                       \
      VM<uint32_t> o,                                                    \
      VM<uint8_t> q,                                                     \
      VM<float> s,                                                       \
      VM<float> w) {                                                     \
    pool_rq_impl<P, G, R>(                                               \
        PTR(k),                                                          \
        PTR(sc),                                                         \
        PTR(b),                                                          \
        PTR(o),                                                          \
        reinterpret_cast<UP<int8_t>>(PTR(q)),                            \
        PTR(s),                                                          \
        PTR(w));                                                         \
  }

DEF_RQ(kpool_rq_r, true)
DEF_RQ(kpool_rq_n, false)
DEF_P(kpool_p4g1_r, 4, 1, true)
DEF_P(kpool_p4g1_n, 4, 1, false)
DEF_P(kpool_p4g2_r, 4, 2, true)
DEF_P(kpool_p4g2_n, 4, 2, false)
DEF_P(kpool_p8g1_r, 8, 1, true)
DEF_P(kpool_p8g1_n, 8, 1, false)
DEF_P(kpool_p16g1_r, 16, 1, true)
DEF_P(kpool_p16g1_n, 16, 1, false)

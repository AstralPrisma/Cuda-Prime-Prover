// SPDX-License-Identifier: MIT
// Ultra-fast CUDA backend for CudaPrimeProver:
//   - Hybrid Mixed-Radix {1, 3, 5, 6} * 2^s Split-Prime NTT:
//       * 1-root Montgomery twiddles on global outer stages (tiny L2 footprint for sm_86/89/100/120)
//       * uint2 Harvey-Shoup twiddles on fused DIF+Mul/Square+DIT shared-memory tiles
//   - 2.5-Convolution Half-Length Redundant Montgomery REDC (0 <= X < 2*N):
//       * Conv 1 (2m): X * Y * scale_a (folds small-base a < 2^31 directly with ZERO extra NTTs!)
//       * Conv 2 (2m): q = (T_lo * N') mod R
//       * Conv 3 (HALF-LENGTH m cyclic!): S = (q * N + T_lo + T_hi) mod (R - 1)
//       * Zero CUB scans, zero serial compare<<<1,1>>>, zero conditional N subtraction in loop!
//   - GPU-accelerated Newton inverse for N' and GPU squaring for R^2 mod N (ms setup even at 4M bits!)
//   - 4/5-bit sliding window with DIF-cached odd powers for large bases
//   - Montgomery Ladder for Lucas/Morrison (2 mont()/bit for Q=+-1 vs 5.5 mont()/bit!)
#include "backend.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpprove {
namespace {

inline void ck(cudaError_t e, const char* where = "CUDA") {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
    }
}

inline uint32_t pow_mod_host(uint32_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1, x = a % p;
    while (e) {
        if (e & 1) r = (r * x) % p;
        x = (x * x) % p;
        e >>= 1;
    }
    return static_cast<uint32_t>(r);
}

inline uint32_t shoup_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
}

inline uint32_t to_mont_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) % p);
}

static constexpr uint32_t kP0 = 880803841u;   // 14 * 15 * 2^22 + 1, g = 26
static constexpr uint32_t kP1 = 943718401u;   // 15 * 15 * 2^22 + 1, g = 7
static constexpr uint32_t kG0 = 26u;
static constexpr uint32_t kG1 = 7u;
static constexpr uint64_t kP0P1 = static_cast<uint64_t>(kP0) * static_cast<uint64_t>(kP1);

template<int Plane> struct PrimeTraits;

template<> struct PrimeTraits<0> {
    static constexpr uint32_t P = 880803841u;
    static constexpr uint32_t NPRIME = 880803839u;
    static constexpr uint32_t W4 = 121444121u,      W4_S = 592184665u;
    static constexpr uint32_t W4I = 759359720u,     W4I_S = 3702782630u;
    static constexpr uint32_t W8_1 = 547680885u,    W8_1_S = 2670596312u;
    static constexpr uint32_t W8_3 = 541389217u,    W8_3_S = 2639916940u;
    static constexpr uint32_t W8I_1 = 339414624u,   W8I_1_S = 1655050355u;
    static constexpr uint32_t W8I_3 = 333122956u,   W8I_3_S = 1624370983u;
    static constexpr uint32_t W16_1 = 836988352u,   W16_1_S = 4081314626u;
    static constexpr uint32_t W16_3 = 313224560u,   W16_3_S = 1527342614u;
    static constexpr uint32_t W16_5 = 636555056u,   W16_5_S = 3103963698u;
    static constexpr uint32_t W16_7 = 598721714u,   W16_7_S = 2919481116u;
    static constexpr uint32_t W16I_1 = 282082127u,  W16I_1_S = 1375486179u;
    static constexpr uint32_t W16I_3 = 244248785u,  W16I_3_S = 1191003597u;
    static constexpr uint32_t W16I_5 = 567579281u,  W16I_5_S = 2767624681u;
    static constexpr uint32_t W16I_7 = 43815489u,   W16I_7_S = 213652669u;
    static constexpr uint32_t INV2 = 440401921u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 609793630u,      K3_S = 2973469887u;
    static constexpr uint32_t C5_M1 = 220200960u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 763127070u,   C5_M2_S = 3721152946u;
    static constexpr uint32_t C5_A = 690446628u,    C5_A_S = 3366749267u;
    static constexpr uint32_t C5_B = 417189810u,    C5_B_S = 2034296975u;
};

template<> struct PrimeTraits<1> {
    static constexpr uint32_t P = 943718401u;
    static constexpr uint32_t NPRIME = 943718399u;
    static constexpr uint32_t W4 = 30720u,          W4_S = 139810u;
    static constexpr uint32_t W4I = 943687681u,     W4I_S = 4294827485u;
    static constexpr uint32_t W8_1 = 840113271u,    W8_1_S = 3823448838u;
    static constexpr uint32_t W8_3 = 412572973u,    W8_3_S = 1877665439u;
    static constexpr uint32_t W8I_1 = 531145428u,   W8I_1_S = 2417301856u;
    static constexpr uint32_t W8I_3 = 103605130u,   W8I_3_S = 471518457u;
    static constexpr uint32_t W16_1 = 732605208u,   W16_1_S = 3334167698u;
    static constexpr uint32_t W16_3 = 364165651u,   W16_3_S = 1657358338u;
    static constexpr uint32_t W16_5 = 779281113u,   W16_5_S = 3546594928u;
    static constexpr uint32_t W16_7 = 330873266u,   W16_7_S = 1505840995u;
    static constexpr uint32_t W16I_1 = 612845135u,  W16I_1_S = 2789126300u;
    static constexpr uint32_t W16I_3 = 164437288u,  W16I_3_S = 748372367u;
    static constexpr uint32_t W16I_5 = 579552750u,  W16I_5_S = 2637608957u;
    static constexpr uint32_t W16I_7 = 211113193u,  W16I_7_S = 960799597u;
    static constexpr uint32_t INV2 = 471859201u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 504997111u,      K3_S = 2298297960u;
    static constexpr uint32_t C5_M1 = 235929600u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 518128660u,   C5_M2_S = 2358061099u;
    static constexpr uint32_t C5_A = 20655776u,     C5_A_S = 94006731u;
    static constexpr uint32_t C5_B = 243047197u,    C5_B_S = 1106134797u;
};

template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul(uint32_t a, uint32_t w, uint32_t ws) {
    return a * w - __umulhi(a, ws) * P;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul2(uint32_t a, uint2 tw) {
    return shoup_mul<P>(a, tw.x, tw.y);
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME, mp_hi = __umulhi(m, P);
    uint32_t u = hi + mp_hi + static_cast<uint32_t>(lo != 0u);
    if (u >= P) u -= P;
    return u;
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul_lazy(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME, mp_hi = __umulhi(m, P);
    return hi + mp_hi + static_cast<uint32_t>(lo != 0u);
}
template<uint32_t P>
__device__ __forceinline__ uint32_t add2p(uint32_t a, uint32_t b) {
    uint32_t s = a + b; if (s >= 2u * P) s -= 2u * P; return s;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub2p(uint32_t a, uint32_t b) {
    uint32_t d = a + 2u * P - b; if (d >= 2u * P) d -= 2u * P; return d;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub4p(uint32_t a, uint32_t b) {
    return a + 2u * P - b;
}

template<typename Tr>
__device__ __forceinline__ void dft8_dif_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[4]), t4 = sub2p<P>(x[0], x[4]);
    uint32_t t1 = add2p<P>(x[1], x[5]), t5 = shoup_mul<P>(sub4p<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    uint32_t t2 = add2p<P>(x[2], x[6]), t6 = shoup_mul<P>(sub4p<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    uint32_t t3 = add2p<P>(x[3], x[7]), t7 = shoup_mul<P>(sub4p<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);
    uint32_t u0 = add2p<P>(t0, t2), u2 = sub2p<P>(t0, t2);
    uint32_t u1 = add2p<P>(t1, t3), u3 = shoup_mul<P>(sub4p<P>(t1, t3), Tr::W4, Tr::W4_S);
    uint32_t u4 = add2p<P>(t4, t6), u6 = sub2p<P>(t4, t6);
    uint32_t u5 = add2p<P>(t5, t7), u7 = shoup_mul<P>(sub4p<P>(t5, t7), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(u0, u1); x[1] = sub2p<P>(u0, u1);
    x[2] = add2p<P>(u2, u3); x[3] = sub2p<P>(u2, u3);
    x[4] = add2p<P>(u4, u5); x[5] = sub2p<P>(u4, u5);
    x[6] = add2p<P>(u6, u7); x[7] = sub2p<P>(u6, u7);
}

template<typename Tr>
__device__ __forceinline__ void dft8_dit_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t u0 = add2p<P>(x[0], x[1]), u1 = sub2p<P>(x[0], x[1]);
    uint32_t u2 = add2p<P>(x[2], x[3]), u3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    uint32_t u4 = add2p<P>(x[4], x[5]), u5 = sub2p<P>(x[4], x[5]);
    uint32_t u6 = add2p<P>(x[6], x[7]), u7 = shoup_mul<P>(sub4p<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);
    uint32_t t0 = add2p<P>(u0, u2), t2 = sub2p<P>(u0, u2);
    uint32_t t1 = add2p<P>(u1, u3), t3 = sub2p<P>(u1, u3);
    uint32_t t4 = add2p<P>(u4, u6), t6 = shoup_mul<P>(sub4p<P>(u4, u6), Tr::W4I, Tr::W4I_S);
    uint32_t t5 = shoup_mul<P>(add2p<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    uint32_t t7 = shoup_mul<P>(sub4p<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);
    x[0] = add2p<P>(t0, t4); x[4] = sub2p<P>(t0, t4);
    x[1] = add2p<P>(t1, t5); x[5] = sub2p<P>(t1, t5);
    x[2] = add2p<P>(t2, t6); x[6] = sub2p<P>(t2, t6);
    x[3] = add2p<P>(t3, t7); x[7] = sub2p<P>(t3, t7);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dif_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    uint32_t a0 = add2p<P>(x[0], x[8]),  a8  = sub2p<P>(x[0], x[8]);
    uint32_t a1 = add2p<P>(x[1], x[9]),  a9  = shoup_mul<P>(sub4p<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    uint32_t a2 = add2p<P>(x[2], x[10]), a10 = shoup_mul<P>(sub4p<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    uint32_t a3 = add2p<P>(x[3], x[11]), a11 = shoup_mul<P>(sub4p<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    uint32_t a4 = add2p<P>(x[4], x[12]), a12 = shoup_mul<P>(sub4p<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    uint32_t a5 = add2p<P>(x[5], x[13]), a13 = shoup_mul<P>(sub4p<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    uint32_t a6 = add2p<P>(x[6], x[14]), a14 = shoup_mul<P>(sub4p<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    uint32_t a7 = add2p<P>(x[7], x[15]), a15 = shoup_mul<P>(sub4p<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dif_const_halfzero(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    x[8]  = x[0];
    x[9]  = shoup_mul<P>(x[1], Tr::W16_1, Tr::W16_1_S);
    x[10] = shoup_mul<P>(x[2], Tr::W8_1,  Tr::W8_1_S);
    x[11] = shoup_mul<P>(x[3], Tr::W16_3, Tr::W16_3_S);
    x[12] = shoup_mul<P>(x[4], Tr::W4,    Tr::W4_S);
    x[13] = shoup_mul<P>(x[5], Tr::W16_5, Tr::W16_5_S);
    x[14] = shoup_mul<P>(x[6], Tr::W8_3,  Tr::W8_3_S);
    x[15] = shoup_mul<P>(x[7], Tr::W16_7, Tr::W16_7_S);
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dit_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_const<Tr>(x);
    dft8_dit_const<Tr>(x + 8);
    uint32_t b8  = x[8];
    uint32_t b9  = shoup_mul<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    uint32_t b10 = shoup_mul<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    uint32_t b11 = shoup_mul<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    uint32_t b12 = shoup_mul<P>(x[12], Tr::W4I,    Tr::W4I_S);
    uint32_t b13 = shoup_mul<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    uint32_t b14 = shoup_mul<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    uint32_t b15 = shoup_mul<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    uint32_t a0 = x[0], a1 = x[1], a2 = x[2], a3 = x[3];
    uint32_t a4 = x[4], a5 = x[5], a6 = x[6], a7 = x[7];
    x[0] = add2p<P>(a0, b8);  x[8]  = sub2p<P>(a0, b8);
    x[1] = add2p<P>(a1, b9);  x[9]  = sub2p<P>(a1, b9);
    x[2] = add2p<P>(a2, b10); x[10] = sub2p<P>(a2, b10);
    x[3] = add2p<P>(a3, b11); x[11] = sub2p<P>(a3, b11);
    x[4] = add2p<P>(a4, b12); x[12] = sub2p<P>(a4, b12);
    x[5] = add2p<P>(a5, b13); x[13] = sub2p<P>(a5, b13);
    x[6] = add2p<P>(a6, b14); x[14] = sub2p<P>(a6, b14);
    x[7] = add2p<P>(a7, b15); x[15] = sub2p<P>(a7, b15);
}

template<typename Tr>
__device__ __forceinline__ void dft4_dif_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[2]), t2 = sub2p<P>(x[0], x[2]);
    uint32_t t1 = add2p<P>(x[1], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(t0, t1); x[1] = sub2p<P>(t0, t1);
    x[2] = add2p<P>(t2, t3); x[3] = sub2p<P>(t2, t3);
}

template<typename Tr>
__device__ __forceinline__ void dft4_dit_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[1]), t1 = sub2p<P>(x[0], x[1]);
    uint32_t t2 = add2p<P>(x[2], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = add2p<P>(t0, t2); x[2] = sub2p<P>(t0, t2);
    x[1] = add2p<P>(t1, t3); x[3] = sub2p<P>(t1, t3);
}

template<typename Tr>
__device__ __forceinline__ void apply_r16_twiddles_1root(uint32_t x[16], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1), w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    x[8] = mont_mul_lazy<P, NP>(x[8], w1); x[4] = mont_mul_lazy<P, NP>(x[4], w2);
    x[12] = mont_mul_lazy<P, NP>(x[12], w3); x[2] = mont_mul_lazy<P, NP>(x[2], w4);
    uint32_t a = mont_mul<P, NP>(w4, w1), b = mont_mul<P, NP>(w4, w2), c = mont_mul<P, NP>(w4, w3);
    const uint32_t w8 = mont_mul<P, NP>(w4, w4);
    x[10] = mont_mul_lazy<P, NP>(x[10], a); x[6] = mont_mul_lazy<P, NP>(x[6], b);
    x[14] = mont_mul_lazy<P, NP>(x[14], c); x[1] = mont_mul_lazy<P, NP>(x[1], w8);
    a = mont_mul<P, NP>(w8, w1); b = mont_mul<P, NP>(w8, w2); c = mont_mul<P, NP>(w8, w3);
    const uint32_t w12 = mont_mul<P, NP>(w8, w4);
    x[9] = mont_mul_lazy<P, NP>(x[9], a); x[5] = mont_mul_lazy<P, NP>(x[5], b);
    x[13] = mont_mul_lazy<P, NP>(x[13], c); x[3] = mont_mul_lazy<P, NP>(x[3], w12);
    a = mont_mul<P, NP>(w12, w1); b = mont_mul<P, NP>(w12, w2); c = mont_mul<P, NP>(w12, w3);
    x[11] = mont_mul_lazy<P, NP>(x[11], a); x[7] = mont_mul_lazy<P, NP>(x[7], b);
    x[15] = mont_mul_lazy<P, NP>(x[15], c);
}

template<typename Tr>
__device__ __forceinline__ void apply_r8_twiddles_1root(uint32_t x[8], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1), w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    x[4] = mont_mul_lazy<P, NP>(x[4], w1); x[2] = mont_mul_lazy<P, NP>(x[2], w2);
    x[6] = mont_mul_lazy<P, NP>(x[6], w3); x[1] = mont_mul_lazy<P, NP>(x[1], w4);
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_mul<P, NP>(w4, w1));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_mul<P, NP>(w4, w2));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_mul<P, NP>(w4, w3));
}

template<typename Tr>
__device__ __forceinline__ void apply_r4_twiddles_1root(uint32_t x[4], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1), w3 = mont_mul<P, NP>(w2, w1);
    x[2] = mont_mul_lazy<P, NP>(x[2], w1); x[1] = mont_mul_lazy<P, NP>(x[1], w2);
    x[3] = mont_mul_lazy<P, NP>(x[3], w3);
}

template<typename Tr>
__device__ __forceinline__ void dft3_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t m1 = sub2p<P>(x0, shoup_mul<P>(s, Tr::INV2, Tr::INV2_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x1, x2), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2); y2 = sub2p<P>(m1, m2);
}

template<typename Tr>
__device__ __forceinline__ void dft3_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t m1 = sub2p<P>(x0, shoup_mul<P>(s, Tr::INV2, Tr::INV2_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x2, x1), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2); y2 = sub2p<P>(m1, m2);
}

// InputMode: 0 = in-place r[], 1 = u32_in[0..active-1] with upper half zero, 2 = u32_in[0..len-1] full!
template<typename Tr, int InputMode>
__device__ __forceinline__ void radix3_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2;
    if constexpr (InputMode == 1) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + n2 < active) ? u32_in[j + n2] : 0u;
        x2 = 0u;
    } else if constexpr (InputMode == 2) {
        x0 = u32_in[j]; x1 = u32_in[j + n2]; x2 = u32_in[j + 2 * n2];
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2];
    }
    uint32_t y0, y1, y2;
    dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
    r[j] = y0; r[j + n2] = mont_mul_lazy<P, NP>(y1, w1); r[j + 2 * n2] = mont_mul_lazy<P, NP>(y2, w2);
}

template<int InputMode>
__global__ void ntt_radix3_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int active) {
    if (blockIdx.y == 0) radix3_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, n2, active);
    else                 radix3_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, n2, active);
}

template<typename Tr>
__device__ __forceinline__ void radix3_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int n2) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t u0 = r[j], u1 = mont_mul_lazy<P, NP>(r[j + n2], w1), u2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    uint32_t y0, y1, y2;
    dft3_inv_apply<Tr>(u0, u1, u2, y0, y1, y2);
    r[j] = y0; r[j + n2] = y1; r[j + 2 * n2] = y2;
}

__global__ void ntt_radix3_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2) {
    if (blockIdx.y == 0) radix3_dit_plane<PrimeTraits<0>>(r0, w0, n2);
    else                 radix3_dit_plane<PrimeTraits<1>>(r1, w1, n2);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix6_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int U, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    uint32_t x0, x1, x2, x3, x4, x5;
    if constexpr (InputMode == 1) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + U < active) ? u32_in[j + U] : 0u;
        x2 = (j + 2 * U < active) ? u32_in[j + 2 * U] : 0u;
        x3 = 0u; x4 = 0u; x5 = 0u;
    } else if constexpr (InputMode == 2) {
        x0 = u32_in[j]; x1 = u32_in[j + U]; x2 = u32_in[j + 2 * U];
        x3 = u32_in[j + 3 * U]; x4 = u32_in[j + 4 * U]; x5 = u32_in[j + 5 * U];
    } else {
        x0 = r[j]; x1 = r[j + U]; x2 = r[j + 2 * U];
        x3 = r[j + 3 * U]; x4 = r[j + 4 * U]; x5 = r[j + 5 * U];
    }
    uint32_t a0, a1, a2, b0, b1, b2;
    dft3_fwd_apply<Tr>(x0, x2, x4, a0, a1, a2);
    dft3_fwd_apply<Tr>(x1, x3, x5, b0, b1, b2);
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_mul<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_mul<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_mul<P, NP>(wb1, wb1);
    a1 = mont_mul_lazy<P, NP>(a1, wa1); a2 = mont_mul_lazy<P, NP>(a2, wa2);
    b1 = mont_mul_lazy<P, NP>(b1, wb1); b2 = mont_mul_lazy<P, NP>(b2, wb2);
    r[j] = add2p<P>(a0, b0);         r[j + U]     = mont_mul_lazy<P, NP>(sub2p<P>(a0, b0), w2s);
    r[j + 2 * U] = add2p<P>(a1, b1); r[j + 3 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a1, b1), w2s);
    r[j + 4 * U] = add2p<P>(a2, b2); r[j + 5 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a2, b2), w2s);
}

template<int InputMode>
__global__ void ntt_radix6_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U, int active) {
    if (blockIdx.y == 0) radix6_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, U, active);
    else                 radix6_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, U, active);
}

template<typename Tr>
__device__ __forceinline__ void radix6_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int U) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_mul<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_mul<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_mul<P, NP>(wb1, wb1);
    const uint32_t u0 = r[j],         v0 = mont_mul_lazy<P, NP>(r[j + U],     w2s);
    const uint32_t u1 = r[j + 2 * U], v1 = mont_mul_lazy<P, NP>(r[j + 3 * U], w2s);
    const uint32_t u2 = r[j + 4 * U], v2 = mont_mul_lazy<P, NP>(r[j + 5 * U], w2s);
    uint32_t a0 = add2p<P>(u0, v0), b0 = sub2p<P>(u0, v0);
    uint32_t a1 = mont_mul_lazy<P, NP>(add2p<P>(u1, v1), wa1), b1 = mont_mul_lazy<P, NP>(sub2p<P>(u1, v1), wb1);
    uint32_t a2 = mont_mul_lazy<P, NP>(add2p<P>(u2, v2), wa2), b2 = mont_mul_lazy<P, NP>(sub2p<P>(u2, v2), wb2);
    uint32_t x0, x1, x2, x3, x4, x5;
    dft3_inv_apply<Tr>(a0, a1, a2, x0, x2, x4);
    dft3_inv_apply<Tr>(b0, b1, b2, x1, x3, x5);
    r[j] = x0; r[j + U] = x1; r[j + 2 * U] = x2; r[j + 3 * U] = x3; r[j + 4 * U] = x4; r[j + 5 * U] = x5;
}

__global__ void ntt_radix6_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U) {
    if (blockIdx.y == 0) radix6_dit_plane<PrimeTraits<0>>(r0, w0, U);
    else                 radix6_dit_plane<PrimeTraits<1>>(r1, w1, U);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix5_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2, x3, x4;
    if constexpr (InputMode == 1) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + n2 < active) ? u32_in[j + n2] : 0u;
        x2 = (j + 2 * n2 < active) ? u32_in[j + 2 * n2] : 0u;
        x3 = 0u; x4 = 0u;
    } else if constexpr (InputMode == 2) {
        x0 = u32_in[j]; x1 = u32_in[j + n2]; x2 = u32_in[j + 2 * n2];
        x3 = u32_in[j + 3 * n2]; x4 = u32_in[j + 4 * n2];
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2]; x3 = r[j + 3 * n2]; x4 = r[j + 4 * n2];
    }
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    const uint32_t y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    r[j] = y0;
    r[j + n2]     = mont_mul_lazy<P, NP>(add2p<P>(p1, s1), w1);
    r[j + 2 * n2] = mont_mul_lazy<P, NP>(add2p<P>(p2, s2), w2);
    r[j + 3 * n2] = mont_mul_lazy<P, NP>(sub2p<P>(p2, s2), w3);
    r[j + 4 * n2] = mont_mul_lazy<P, NP>(sub2p<P>(p1, s1), w4);
}

template<int InputMode>
__global__ void ntt_radix5_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int active) {
    if (blockIdx.y == 0) radix5_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, n2, active);
    else                 radix5_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, n2, active);
}

template<typename Tr>
__device__ __forceinline__ void radix5_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int n2) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    const uint32_t x0 = r[j];
    const uint32_t x1 = mont_mul_lazy<P, NP>(r[j + n2], w1), x2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    const uint32_t x3 = mont_mul_lazy<P, NP>(r[j + 3 * n2], w3), x4 = mont_mul_lazy<P, NP>(r[j + 4 * n2], w4);
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    const uint32_t y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    r[j] = y0; r[j + n2] = add2p<P>(p1, s1); r[j + 2 * n2] = add2p<P>(p2, s2);
    r[j + 3 * n2] = sub2p<P>(p2, s2); r[j + 4 * n2] = sub2p<P>(p1, s1);
}

__global__ void ntt_radix5_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2) {
    if (blockIdx.y == 0) radix5_dit_plane<PrimeTraits<0>>(r0, w0, n2);
    else                 radix5_dit_plane<PrimeTraits<1>>(r1, w1, n2);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix16_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { const int p = pos + t * unit; x[t] = (p < active) ? u32_in[p] : 0u; }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = u32_in[pos + t * unit];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
        dft16_dif_const<Tr>(x);
    }
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

template<int InputMode>
__global__ __launch_bounds__(256, 4) void ntt_radix16_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix16_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix16_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix16_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

__global__ __launch_bounds__(256, 4) void ntt_radix16_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix16_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix16_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix8_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) { const int p = pos + t * unit; x[t] = (p < active) ? u32_in[p] : 0u; }
        x[4] = x[5] = x[6] = x[7] = 0u;
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = u32_in[pos + t * unit];
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    }
    dft8_dif_const<Tr>(x);
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}

template<int InputMode>
__global__ __launch_bounds__(256, 6) void ntt_radix8_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix8_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix8_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix8_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft8_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}

__global__ __launch_bounds__(256, 6) void ntt_radix8_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix8_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix8_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix4_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4];
    if constexpr (InputMode == 1) {
        x[0] = (pos < active) ? u32_in[pos] : 0u;
        x[1] = (pos + unit < active) ? u32_in[pos + unit] : 0u;
        x[2] = x[3] = 0u;
    } else if constexpr (InputMode == 2) {
        x[0] = u32_in[pos]; x[1] = u32_in[pos + unit]; x[2] = u32_in[pos + 2 * unit]; x[3] = u32_in[pos + 3 * unit];
    } else {
        x[0] = a[pos]; x[1] = a[pos + unit]; x[2] = a[pos + 2 * unit]; x[3] = a[pos + 3 * unit];
    }
    dft4_dif_const<Tr>(x);
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    a[pos] = x[0]; a[pos + unit] = x[1]; a[pos + 2 * unit] = x[2]; a[pos + 3 * unit] = x[3];
}

template<int InputMode>
__global__ void ntt_radix4_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix4_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix4_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix4_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4] = {a[pos], a[pos + unit], a[pos + 2 * unit], a[pos + 3 * unit]};
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft4_dit_const<Tr>(x);
    a[pos] = x[0]; a[pos + unit] = x[1]; a[pos + 2 * unit] = x[2]; a[pos + 3 * unit] = x[3];
}

__global__ void ntt_radix4_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix4_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix4_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix2_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t w = __ldg(&w_tab[j]);
    if constexpr (InputMode == 1) {
        const uint32_t u = (pos < active) ? u32_in[pos] : 0u;
        a[pos] = u; a[pos + unit] = mont_mul_lazy<P, NP>(u, w);
    } else if constexpr (InputMode == 2) {
        const uint32_t u = u32_in[pos], v = u32_in[pos + unit];
        a[pos] = add2p<P>(u, v); a[pos + unit] = mont_mul_lazy<P, NP>(sub2p<P>(u, v), w);
    } else {
        const uint32_t u = a[pos], v = a[pos + unit];
        a[pos] = add2p<P>(u, v); a[pos + unit] = mont_mul_lazy<P, NP>(sub2p<P>(u, v), w);
    }
}

template<int InputMode>
__global__ void ntt_radix2_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix2_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix2_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix2_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t u = a[pos], v = mont_mul_lazy<P, NP>(a[pos + unit], __ldg(&w_tab[j]));
    a[pos] = add2p<P>(u, v); a[pos + unit] = sub2p<P>(u, v);
}

__global__ void ntt_radix2_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix2_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix2_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

// ==================== FUSED SHARED-MEMORY TILE KERNELS ====================

// ==================== 3-PASS FUSED MIXED-RADIX TOP-GROUP NTT (C = 32, ZERO-PAD, 1-ROOT MONT) ====================
template<typename Tr>
__device__ __forceinline__ void dft2_const(uint32_t x[2]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u = x[0], v = x[1];
    x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
}

template<typename Tr>
__device__ __forceinline__ void dft5_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}

template<typename Tr>
__device__ __forceinline__ void dft5_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}

__device__ __forceinline__ int bitrev4_fast(int v) {
    return ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
}

// Multiply x[0..15] at slots rho = 16*tt + i by w1^ntt_freq(rho, 2^G) using 1 uint32 load w1 = col_w1[col]!
template<typename Tr, int G>
__device__ __forceinline__ void apply_top_col_tw_1root(uint32_t x[16], uint32_t w1, int tt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int RL = 1 << (G - 4);
    constexpr int N_SUB = 16 / RL;
    if constexpr (G == 4) {
        apply_r16_twiddles_1root<Tr>(x, w1);
        return;
    }
    const uint32_t w2  = mont_mul<P, NP>(w1, w1);
    const uint32_t w4  = mont_mul<P, NP>(w2, w2);
    const uint32_t w8  = mont_mul<P, NP>(w4, w4);
    const uint32_t w16 = mont_mul<P, NP>(w8, w8);
    // R_mont = 2^32 mod P = (-P) % P? No: 2^32 mod P = (uint32_t)((1ull<<32)%P)
    constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    const int f0 = bitrev4_fast(tt * N_SUB);
    uint32_t b0 = R_MONT;
    if (f0 & 1) b0 = mont_mul<P, NP>(b0, w1);
    if (f0 & 2) b0 = mont_mul<P, NP>(b0, w2);
    if (f0 & 4) b0 = mont_mul<P, NP>(b0, w4);
    if (f0 & 8) b0 = mont_mul<P, NP>(b0, w8);

    if constexpr (G == 8) {
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1), u4 = mont_mul<P, NP>(u2, u2);
        const uint32_t s1 = mont_mul<P, NP>(b0, u1), s2 = mont_mul<P, NP>(b0, u2), s3 = mont_mul<P, NP>(b0, u3);
        x[0]  = mont_mul_lazy<P, NP>(x[0],  b0); x[8]  = mont_mul_lazy<P, NP>(x[8],  s1);
        x[4]  = mont_mul_lazy<P, NP>(x[4],  s2); x[12] = mont_mul_lazy<P, NP>(x[12], s3);
        x[2]  = mont_mul_lazy<P, NP>(x[2],  mont_mul<P, NP>(b0, u4));
        x[10] = mont_mul_lazy<P, NP>(x[10], mont_mul<P, NP>(s1, u4));
        x[6]  = mont_mul_lazy<P, NP>(x[6],  mont_mul<P, NP>(s2, u4));
        x[14] = mont_mul_lazy<P, NP>(x[14], mont_mul<P, NP>(s3, u4));
        const uint32_t u8 = mont_mul<P, NP>(u4, u4);
        x[1]  = mont_mul_lazy<P, NP>(x[1],  mont_mul<P, NP>(b0, u8));
        x[9]  = mont_mul_lazy<P, NP>(x[9],  mont_mul<P, NP>(s1, u8));
        x[5]  = mont_mul_lazy<P, NP>(x[5],  mont_mul<P, NP>(s2, u8));
        x[13] = mont_mul_lazy<P, NP>(x[13], mont_mul<P, NP>(s3, u8));
        const uint32_t u12 = mont_mul<P, NP>(u8, u4);
        x[3]  = mont_mul_lazy<P, NP>(x[3],  mont_mul<P, NP>(b0, u12));
        x[11] = mont_mul_lazy<P, NP>(x[11], mont_mul<P, NP>(s1, u12));
        x[7]  = mont_mul_lazy<P, NP>(x[7],  mont_mul<P, NP>(s2, u12));
        x[15] = mont_mul_lazy<P, NP>(x[15], mont_mul<P, NP>(s3, u12));
    } else if constexpr (G == 7) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1), u4 = mont_mul<P, NP>(u2, u2);
        const uint32_t bs[2] = {b0, b1};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t s = bs[k];
            const uint32_t s1 = mont_mul<P, NP>(s, u1), s2 = mont_mul<P, NP>(s, u2), s3 = mont_mul<P, NP>(s, u3);
            x[8*k+0] = mont_mul_lazy<P, NP>(x[8*k+0], s);  x[8*k+4] = mont_mul_lazy<P, NP>(x[8*k+4], s1);
            x[8*k+2] = mont_mul_lazy<P, NP>(x[8*k+2], s2); x[8*k+6] = mont_mul_lazy<P, NP>(x[8*k+6], s3);
            x[8*k+1] = mont_mul_lazy<P, NP>(x[8*k+1], mont_mul<P, NP>(s,  u4));
            x[8*k+5] = mont_mul_lazy<P, NP>(x[8*k+5], mont_mul<P, NP>(s1, u4));
            x[8*k+3] = mont_mul_lazy<P, NP>(x[8*k+3], mont_mul<P, NP>(s2, u4));
            x[8*k+7] = mont_mul_lazy<P, NP>(x[8*k+7], mont_mul<P, NP>(s3, u4));
        }
    } else if constexpr (G == 6) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t b2 = mont_mul<P, NP>(b0, w4);
        const uint32_t b3 = mont_mul<P, NP>(b1, w4);
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1);
        const uint32_t bs[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bk = bs[k];
            x[4*k+0] = mont_mul_lazy<P, NP>(x[4*k+0], bk);
            x[4*k+2] = mont_mul_lazy<P, NP>(x[4*k+2], mont_mul<P, NP>(bk, u1));
            x[4*k+1] = mont_mul_lazy<P, NP>(x[4*k+1], mont_mul<P, NP>(bk, u2));
            x[4*k+3] = mont_mul_lazy<P, NP>(x[4*k+3], mont_mul<P, NP>(bk, u3));
        }
    } else if constexpr (G == 5) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t b2 = mont_mul<P, NP>(b0, w4);
        const uint32_t b3 = mont_mul<P, NP>(b1, w4);
        const uint32_t b4 = mont_mul<P, NP>(b0, w2);
        const uint32_t b5 = mont_mul<P, NP>(b1, w2);
        const uint32_t b6 = mont_mul<P, NP>(b2, w2);
        const uint32_t b7 = mont_mul<P, NP>(b3, w2);
        const uint32_t bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t bk = bs[k];
            x[2*k+0] = mont_mul_lazy<P, NP>(x[2*k+0], bk);
            x[2*k+1] = mont_mul_lazy<P, NP>(x[2*k+1], mont_mul<P, NP>(bk, w16));
        }
    }
}

template<typename Tr, int G, int R, int InputMode>
__device__ __forceinline__ void top_fused_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint2* __restrict__ tw_q, const uint32_t* __restrict__ col_w1,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * 32, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << 5;
    const int pm = Q << tile_log;

    if constexpr (R > 1) {
        const int c = tid & 31, wid = tid >> 5, nwarps = R * RL;
        const int col = col_base + c;
        const uint32_t rc = __ldg(&rad_col[col]);
        for (int row = wid; row < Q; row += nwarps) {
            const int j = (row << tile_log) + col;
            const uint32_t w1 = mont_mul<P, NP>(rc, __ldg(&rad_row[row]));
            if constexpr (R == 3) {
                uint32_t x0, x1, x2;
                if constexpr (InputMode == 1) {
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    x2 = 0u; // active <= len/2 = 1.5*pm < 2*pm!
                } else if constexpr (InputMode == 2) {
                    x0 = u32_in[j]; x1 = u32_in[j + pm]; x2 = u32_in[j + 2 * pm];
                } else {
                    x0 = r[j]; x1 = r[j + pm]; x2 = r[j + 2 * pm];
                }
                uint32_t y0, y1, y2;
                dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
            } else {
                uint32_t x0, x1, x2, x3, x4;
                if constexpr (InputMode == 1) {
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    x2 = (j + 2 * pm < active) ? u32_in[j + 2 * pm] : 0u;
                    x3 = 0u; x4 = 0u; // active <= len/2 = 2.5*pm < 3*pm!
                } else if constexpr (InputMode == 2) {
                    x0 = u32_in[j]; x1 = u32_in[j + pm]; x2 = u32_in[j + 2 * pm];
                    x3 = u32_in[j + 3 * pm]; x4 = u32_in[j + 4 * pm];
                } else {
                    x0 = r[j]; x1 = r[j + pm]; x2 = r[j + 2 * pm];
                    x3 = r[j + 3 * pm]; x4 = r[j + 4 * pm];
                }
                uint32_t y0, y1, y2, y3, y4;
                dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t w3 = mont_mul<P, NP>(w2, w1);
                const uint32_t w4 = mont_mul<P, NP>(w2, w2);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
                smt[3 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y3, w3);
                smt[4 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y4, w4);
            }
        }
        __syncthreads();
    }

    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & 31, tt = t >> 5;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        if constexpr (R > 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = sm_sl[i * 32 + c];
            dft16_dif_const<Tr>(x);
        } else if constexpr (InputMode == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = (i << tile_log) + col;
                x[i] = (idx < active) ? u32_in[idx] : 0u;
            }
            dft16_dif_const_halfzero<Tr>(x);
        } else if constexpr (InputMode == 2) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = u32_in[(i << tile_log) + col];
            dft16_dif_const<Tr>(x);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = r[(i << tile_log) + col];
            dft16_dif_const<Tr>(x);
        }
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1[col]));
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[(i << tile_log) + col] = x[i];
        return;
    }

    // G in {5, 6, 7, 8}: Stage 0 (radix-16 down column) -> smem -> Stage 1 (radix-RL in registers)
    if constexpr (R > 1) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = sm_sl[(tt + k * RL) * 32 + c];
        dft16_dif_const<Tr>(x);
    } else if constexpr (InputMode == 1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = ((tt + k * RL) << tile_log) + col;
            x[k] = (idx < active) ? u32_in[idx] : 0u;
        }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = u32_in[((tt + k * RL) << tile_log) + col];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = r[((tt + k * RL) << tile_log) + col];
        dft16_dif_const<Tr>(x);
    }
    if constexpr (R > 1) __syncthreads(); // ensure all reads of sm_sl finished before overwrite
    sm_sl[tt * 32 + c] = x[0];
    #pragma unroll
    for (int k = 1; k < 16; ++k) {
        sm_sl[(tt + k * RL) * 32 + c] = shoup_mul2<P>(x[k], __ldg(&tw_q[(k - 1) * RL + tt]));
    }
    __syncthreads();

    const int rbase = tt << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = sm_sl[(rbase + i) * 32 + c];
    if constexpr (RL == 16) {
        dft16_dif_const<Tr>(x);
    } else if constexpr (RL == 8) {
        dft8_dif_const<Tr>(x); dft8_dif_const<Tr>(x + 8);
    } else if constexpr (RL == 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) dft4_dif_const<Tr>(x + 4 * k);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
    }
    apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1[col]), tt);
    #pragma unroll
    for (int i = 0; i < 16; ++i) r_sl[((rbase + i) << tile_log) + col] = x[i];
}

template<typename Tr, int G, int R>
__device__ __forceinline__ void top_fused_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint2* __restrict__ tw_qi, const uint32_t* __restrict__ col_w1i,
    int tile_log, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * 32, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << 5;
    const int pm = Q << tile_log;
    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & 31, tt = t >> 5;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[(i << tile_log) + col] = x[i];
            return;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm_sl[i * 32 + c] = x[i];
        }
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1i[col]), tt);
        if constexpr (RL == 16) {
            dft16_dit_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dit_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[(rbase + i) * 32 + c] = x[i];
        __syncthreads();

        x[0] = sm_sl[tt * 32 + c];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            x[k] = shoup_mul2<P>(sm_sl[(tt + k * RL) * 32 + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
        }
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) r[((tt + k * RL) << tile_log) + col] = x[k];
            return;
        } else {
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm_sl[(tt + k * RL) * 32 + c] = x[k];
        }
    }

    if constexpr (R > 1) {
        __syncthreads();
        const int cc = tid & 31, wid = tid >> 5, nwarps = R * RL;
        const int col2 = col_base + cc;
        const uint32_t rc = __ldg(&rad_coli[col2]);
        for (int row = wid; row < Q; row += nwarps) {
            const int j = (row << tile_log) + col2;
            const uint32_t w1 = mont_mul<P, NP>(rc, __ldg(&rad_rowi[row]));
            if constexpr (R == 3) {
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t x0 = smt[row * 32 + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + cc], w2);
                uint32_t y0, y1, y2;
                dft3_inv_apply<Tr>(x0, x1, x2, y0, y1, y2);
                r[j] = y0; r[j + pm] = y1; r[j + 2 * pm] = y2;
            } else {
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t w3 = mont_mul<P, NP>(w2, w1);
                const uint32_t w4 = mont_mul<P, NP>(w2, w2);
                const uint32_t x0 = smt[row * 32 + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + cc], w2);
                const uint32_t x3 = mont_mul_lazy<P, NP>(smt[3 * SHW + row * 32 + cc], w3);
                const uint32_t x4 = mont_mul_lazy<P, NP>(smt[4 * SHW + row * 32 + cc], w4);
                uint32_t y0, y1, y2, y3, y4;
                dft5_inv_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                r[j] = y0; r[j + pm] = y1; r[j + 2 * pm] = y2; r[j + 3 * pm] = y3; r[j + 4 * pm] = y4;
            }
        }
    }
}

template<int G, int R, int InputMode>
__global__ __launch_bounds__((1 << (G - 4)) * 32 * R) void ntt_top_fused_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1,
    int tile_log, int active) {
    __shared__ uint32_t smt[R * (1 << G) * 32];
    if (blockIdx.y == 0) top_fused_dif_plane<PrimeTraits<0>, G, R, InputMode>(u32_in, r0, rc0, rr0, tq0, cw0, tile_log, active, smt);
    else                 top_fused_dif_plane<PrimeTraits<1>, G, R, InputMode>(u32_in, r1, rc1, rr1, tq1, cw1, tile_log, active, smt);
}

template<int G, int R>
__global__ __launch_bounds__((1 << (G - 4)) * 32 * R) void ntt_top_fused_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1,
    int tile_log) {
    __shared__ uint32_t smt[R * (1 << G) * 32];
    if (blockIdx.y == 0) top_fused_dit_plane<PrimeTraits<0>, G, R>(r0, rci0, rri0, tqi0, cwi0, tile_log, smt);
    else                 top_fused_dit_plane<PrimeTraits<1>, G, R>(r1, rci1, rri1, tqi1, cwi1, tile_log, smt);
}

__device__ __forceinline__ int smem_pad(int i) { return i + (i >> 5); }

template<typename Tr, int TileLog, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void small_tile_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd, const uint2* __restrict__ tw_inv,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    constexpr int TILE = 1 << TileLog, HALF = TILE >> 1;
    const int tid = threadIdx.x, base = blockIdx.x << TileLog;
    if constexpr (InputMode == 1) {
        const int i0 = base + tid, i1 = base + tid + HALF;
        s[smem_pad(tid)]        = (i0 < active) ? u32_in[i0] : 0u;
        s[smem_pad(tid + HALF)] = (i1 < active) ? u32_in[i1] : 0u;
    } else if constexpr (InputMode == 2) {
        s[smem_pad(tid)]        = u32_in[base + tid];
        s[smem_pad(tid + HALF)] = u32_in[base + tid + HALF];
    } else {
        s[smem_pad(tid)]        = r[base + tid];
        s[smem_pad(tid + HALF)] = r[base + tid + HALF];
    }
    __syncthreads();
    #pragma unroll
    for (int st = TileLog; st >= 1; --st) {
        const int half = 1 << (st - 1), grp = tid >> (st - 1), j = tid & (half - 1), pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)], v = s[smem_pad(pos + half)];
        s[smem_pad(pos)]        = add2p<P>(u, v);
        s[smem_pad(pos + half)] = shoup_mul2<P>(sub4p<P>(u, v), __ldg(&tw_fwd[(half - 1) + j]));
        __syncthreads();
    }
    if constexpr (DifOnly) {
        r[base + tid]        = shoup_mul2<P>(s[smem_pad(tid)], scale_inv);
        r[base + tid + HALF] = shoup_mul2<P>(s[smem_pad(tid + HALF)], scale_inv);
        return;
    }
    if constexpr (Square) {
        const uint32_t v0 = s[smem_pad(tid)], v1 = s[smem_pad(tid + HALF)];
        s[smem_pad(tid)]        = mont_mul<P, NPRIME>(v0, shoup_mul2<P>(v0, scale_inv));
        s[smem_pad(tid + HALF)] = mont_mul<P, NPRIME>(v1, shoup_mul2<P>(v1, scale_inv));
    } else {
        s[smem_pad(tid)]        = mont_mul<P, NPRIME>(s[smem_pad(tid)],        mul[base + tid]);
        s[smem_pad(tid + HALF)] = mont_mul<P, NPRIME>(s[smem_pad(tid + HALF)], mul[base + tid + HALF]);
    }
    __syncthreads();
    #pragma unroll
    for (int st = 1; st <= TileLog; ++st) {
        const int half = 1 << (st - 1), grp = tid >> (st - 1), j = tid & (half - 1), pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)];
        const uint32_t v = shoup_mul2<P>(s[smem_pad(pos + half)], __ldg(&tw_inv[(half - 1) + j]));
        s[smem_pad(pos)] = add2p<P>(u, v); s[smem_pad(pos + half)] = sub2p<P>(u, v);
        __syncthreads();
    }
    r[base + tid] = s[smem_pad(tid)]; r[base + tid + HALF] = s[smem_pad(tid + HALF)];
}

template<int TileLog, bool Square, bool DifOnly, int InputMode>
__global__ void ntt_small_tile_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd0, const uint2* __restrict__ tw_fwd1,
    const uint2* __restrict__ tw_inv0, const uint2* __restrict__ tw_inv1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    constexpr int TILE = 1 << TileLog;
    __shared__ uint32_t s[TILE + (TILE >> 5) + 1];
    if (blockIdx.y == 0) small_tile_plane<PrimeTraits<0>, TileLog, Square, DifOnly, InputMode>(u32_in, r0, mul0, tw_fwd0, tw_inv0, scale_inv0, active, s);
    else                 small_tile_plane<PrimeTraits<1>, TileLog, Square, DifOnly, InputMode>(u32_in, r1, mul1, tw_fwd1, tw_inv1, scale_inv1, active, s);
}

template<typename Tr, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void tile2048_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_11, const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7, const uint2* __restrict__ tw_inv_11,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 11;
    uint32_t x[16];
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { const int idx = base + tid + (t << 7); x[t] = (idx < active) ? u32_in[idx] : 0u; }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = u32_in[base + tid + (t << 7)];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 7)];
        dft16_dif_const<Tr>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_11[(t - 1) * 128 + tid]));
    __syncthreads();
    const int g7 = tid >> 3, j7 = tid & 7, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos7 + (t << 3))];
    dft16_dif_const<Tr>(x);
    s[smem_pad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 8 + j7]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    dft8_dif_const<Tr>(x); dft8_dif_const<Tr>(x + 8);
    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) { const uint32_t v = x[t]; x[t] = mont_mul<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv)); }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul<P, NPRIME>(x[t], mul[base + tid + (t << 7)]);
    }
    dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos7 + (t << 3))], __ldg(&tw_inv_7[(t - 1) * 8 + j7]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 7))], __ldg(&tw_inv_11[(t - 1) * 128 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = x[t];
}

template<bool Square, bool DifOnly, int InputMode>
__global__ __launch_bounds__(128, 8) void ntt_tile2048_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_11_0, const uint2* __restrict__ tw_fwd_11_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[2048 + 64];
    if (blockIdx.y == 0) tile2048_plane<PrimeTraits<0>, Square, DifOnly, InputMode>(u32_in, r0, mul0, tw_fwd_11_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_11_0, scale_inv0, active, s);
    else                 tile2048_plane<PrimeTraits<1>, Square, DifOnly, InputMode>(u32_in, r1, mul1, tw_fwd_11_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_11_1, scale_inv1, active, s);
}

template<typename Tr, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void tile4096_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_12, const uint2* __restrict__ tw_fwd_8,
    const uint2* __restrict__ tw_inv_8, const uint2* __restrict__ tw_inv_12,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 12;
    uint32_t x[16];
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { const int idx = base + tid + (t << 8); x[t] = (idx < active) ? u32_in[idx] : 0u; }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = u32_in[base + tid + (t << 8)];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 8)];
        dft16_dif_const<Tr>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(tid + (t << 8))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_12[(t - 1) * 256 + tid]));
    __syncthreads();
    const int g8 = tid >> 4, j8 = tid & 15, pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos8 + (t << 4))];
    dft16_dif_const<Tr>(x);
    s[smem_pad(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_8[(t - 1) * 16 + j8]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    dft16_dif_const<Tr>(x);
    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) { const uint32_t v = x[t]; x[t] = mont_mul<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv)); }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul<P, NPRIME>(x[t], mul[base + tid + (t << 8)]);
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos8 + (t << 4))], __ldg(&tw_inv_8[(t - 1) * 16 + j8]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 8))], __ldg(&tw_inv_12[(t - 1) * 256 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = x[t];
}

template<bool Square, bool DifOnly, int InputMode>
__global__ __launch_bounds__(256, 4) void ntt_tile4096_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_12_0, const uint2* __restrict__ tw_fwd_12_1,
    const uint2* __restrict__ tw_fwd_8_0,  const uint2* __restrict__ tw_fwd_8_1,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[4096 + 128];
    if (blockIdx.y == 0) tile4096_plane<PrimeTraits<0>, Square, DifOnly, InputMode>(u32_in, r0, mul0, tw_fwd_12_0, tw_fwd_8_0, tw_inv_8_0, tw_inv_12_0, scale_inv0, active, s);
    else                 tile4096_plane<PrimeTraits<1>, Square, DifOnly, InputMode>(u32_in, r1, mul1, tw_fwd_12_1, tw_fwd_8_1, tw_inv_8_1, tw_inv_12_1, scale_inv1, active, s);
}


template<typename Tr>
__device__ __forceinline__ void tile2048_cached_sq_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_inv_7, const uint2* __restrict__ tw_inv_11,
    uint2 unscale_inv, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 11;
    const int cpos = tid << 4;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint32_t v = mul[base + tid + (t << 7)];
        const uint32_t orig = shoup_mul2<P>(v, unscale_inv);
        x[t] = mont_mul<P, NPRIME>(orig, v);
    }
    dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();
    const int g7 = tid >> 3, j7 = tid & 7, pos7 = (g7 << 7) + j7;
    x[0] = s[smem_pad(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos7 + (t << 3))], __ldg(&tw_inv_7[(t - 1) * 8 + j7]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 7))], __ldg(&tw_inv_11[(t - 1) * 128 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = x[t];
}
__global__ __launch_bounds__(128, 8) void ntt_tile2048_cached_sq_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1,
    uint2 unscale0, uint2 unscale1) {
    __shared__ uint32_t s[2048 + 64];
    if (blockIdx.y == 0) tile2048_cached_sq_plane<PrimeTraits<0>>(r0, mul0, tw_inv_7_0, tw_inv_11_0, unscale0, s);
    else                 tile2048_cached_sq_plane<PrimeTraits<1>>(r1, mul1, tw_inv_7_1, tw_inv_11_1, unscale1, s);
}

template<typename Tr>
__device__ __forceinline__ void tile4096_cached_sq_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_inv_8, const uint2* __restrict__ tw_inv_12,
    uint2 unscale_inv, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 12;
    const int cpos = tid << 4;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint32_t v = mul[base + tid + (t << 8)];
        const uint32_t orig = shoup_mul2<P>(v, unscale_inv);
        x[t] = mont_mul<P, NPRIME>(orig, v);
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();
    const int g8 = tid >> 4, j8 = tid & 15, pos8 = (g8 << 8) + j8;
    x[0] = s[smem_pad(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos8 + (t << 4))], __ldg(&tw_inv_8[(t - 1) * 16 + j8]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 8))], __ldg(&tw_inv_12[(t - 1) * 256 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = x[t];
}
__global__ __launch_bounds__(256, 4) void ntt_tile4096_cached_sq_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1,
    uint2 unscale0, uint2 unscale1) {
    __shared__ uint32_t s[4096 + 128];
    if (blockIdx.y == 0) tile4096_cached_sq_plane<PrimeTraits<0>>(r0, mul0, tw_inv_8_0, tw_inv_12_0, unscale0, s);
    else                 tile4096_cached_sq_plane<PrimeTraits<1>>(r1, mul1, tw_inv_8_1, tw_inv_12_1, unscale1, s);
}

// ==================== ZERO-CUB WARP-SHUFFLE CARRY & ARITHMETIC KERNELS ====================
struct UCarryMap { uint64_t base, thresh; };
struct SCarryMap { int64_t low, t1, t2; };

__host__ __device__ __forceinline__ uint64_t eval_ucm(const UCarryMap& m, uint64_t x) {
    return m.base + static_cast<uint64_t>(x >= m.thresh);
}
__host__ __device__ __forceinline__ UCarryMap compose_ucm(const UCarryMap& left, const UCarryMap& right) {
    if (right.thresh <= left.base)     return UCarryMap{right.base + 1, UINT64_MAX};
    if (right.thresh >  left.base + 1) return UCarryMap{right.base,     UINT64_MAX};
    return UCarryMap{right.base, left.thresh};
}
__device__ __forceinline__ UCarryMap shfl_up_ucm(UCarryMap v, int d) {
    return UCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.base, d), __shfl_up_sync(0xFFFFFFFFu, v.thresh, d)};
}
__device__ __forceinline__ UCarryMap warp_scan_ucm(UCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        UCarryMap prev = shfl_up_ucm(v, off);
        if (lane >= off) v = compose_ucm(prev, v);
    }
    return v;
}

__host__ __device__ __forceinline__ int64_t eval_scm(const SCarryMap& m, int64_t x) {
    return m.low + static_cast<int64_t>(x >= m.t1) + static_cast<int64_t>(x >= m.t2);
}
__host__ __device__ __forceinline__ SCarryMap compose_scm(const SCarryMap& left, const SCarryMap& right) {
    const int64_t y0 = eval_scm(right, left.low);
    const int64_t y1 = eval_scm(right, left.low + 1);
    const int64_t y2 = eval_scm(right, left.low + 2);
    SCarryMap out{y0, INT64_MAX, INT64_MAX};
    int cnt = 0;
    for (int64_t i = 0; i < y1 - y0 && cnt < 2; ++i) { if (cnt++ == 0) out.t1 = left.t1; else out.t2 = left.t1; }
    for (int64_t i = 0; i < y2 - y1 && cnt < 2; ++i) { if (cnt++ == 0) out.t1 = left.t2; else out.t2 = left.t2; }
    return out;
}
__device__ __forceinline__ SCarryMap shfl_up_scm(SCarryMap v, int d) {
    return SCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.low, d),
                     __shfl_up_sync(0xFFFFFFFFu, v.t1, d),
                     __shfl_up_sync(0xFFFFFFFFu, v.t2, d)};
}
__device__ __forceinline__ SCarryMap warp_scan_scm(SCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        SCarryMap prev = shfl_up_scm(v, off);
        if (lane >= off) v = compose_scm(prev, v);
    }
    return v;
}

__device__ __forceinline__ uint64_t crt2_shoup_fast(uint32_t a, uint32_t b) {
    if (a >= kP0) a -= kP0;
    if (b >= kP1) b -= kP1;
    const uint32_t diff = (b >= a) ? (b - a) : (b + kP1 - a);
    const uint32_t q = __umulhi(diff, 68u);
    uint32_t t = diff * 15u - q * kP1;
    if (t >= kP1) t -= kP1;
    return static_cast<uint64_t>(a) + static_cast<uint64_t>(kP0) * static_cast<uint64_t>(t);
}

static constexpr int kCarryThreads = 128;
static constexpr int kCarryBlockLimbs = 1024; // 128 * 8; note m is ALWAYS a multiple of 32 (>= 32)!

__device__ __forceinline__ int swiz64_fast(int k) { return k ^ ((k >> 4) & 7); }
__device__ __forceinline__ int swiz32_8_fast(int k) { return k ^ ((k >> 5) & 7); }

// Conv 1 (out_len = 2*m, scale = 1 or a) & Conv 2 (out_len = m, scale = 1):
// ZERO-BANK-CONFLICT SWIZ64 + warp-shuffle 4-element boundary + 100% COALESCED global stores!
__global__ __launch_bounds__(128, 6) void crt_linear_scale_carry_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ out_u32, UCarryMap* __restrict__ block_maps,
    int coeff_count, int out_len, int g, uint32_t scale_a, uint32_t add0) {
    const int b = blockIdx.x;
    const int b_start = b * kCarryBlockLimbs;
    if (b_start >= out_len) return;
    const int b_len = min(kCarryBlockLimbs, out_len - b_start); // multiple of 32 (>= 32)
    const int active_threads = b_len >> 3; // multiple of 4 (>= 4)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = g2 + g;

    __shared__ uint64_t shc[kCarryBlockLimbs];
    __shared__ uint64_t warp_tail[4][4];
    __shared__ UCarryMap warp_agg[4];

    for (int k = tid; k < b_len; k += kCarryThreads) {
        const int gi = b_start + k;
        shc[swiz64_fast(k)] = (gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
    }
    __syncthreads();

    uint64_t loc[8];
    uint64_t t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t8 = tid << 3;
        #pragma unroll
        for (int m = 0; m < 8; ++m) loc[m] = shc[swiz64_fast(t8 + m)];
        t4 = loc[4]; t3 = loc[5]; t2 = loc[6]; t1 = loc[7];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1);
    uint64_t c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if (lane == 31 && tid < active_threads) {
        warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
    }
    __syncthreads();

    uint32_t d[8];
    UCarryMap mp{0, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            c4 = (b_start >= 4 && b_start - 4 < coeff_count) ? crt2_shoup_fast(r0[b_start - 4], r1[b_start - 4]) : 0ull;
            c3 = (b_start >= 3 && b_start - 3 < coeff_count) ? crt2_shoup_fast(r0[b_start - 3], r1[b_start - 3]) : 0ull;
            c2 = (b_start >= 2 && b_start - 2 < coeff_count) ? crt2_shoup_fast(r0[b_start - 2], r1[b_start - 2]) : 0ull;
            c1 = (b_start >= 1 && b_start - 1 < coeff_count) ? crt2_shoup_fast(r0[b_start - 1], r1[b_start - 1]) : 0ull;
        } else if (lane == 0) {
            c4 = warp_tail[warp - 1][0]; c3 = warp_tail[warp - 1][1];
            c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
        }
        const bool has_g3 = (g < 20);
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (has_g3 ? (c4 >> g3) : 0ull);
        uint64_t carry = (b == 0 && tid == 0) ? static_cast<uint64_t>(add0) : 0ull;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint64_t c0 = loc[m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v * static_cast<uint64_t>(scale_a) + carry;
            d[m] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask) & (d[4] == mask) & (d[5] == mask) & (d[6] == mask) & (d[7] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        UCarryMap wa = (lane < num_warps) ? warp_agg[lane] : UCarryMap{0, UINT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            UCarryMap prev = shfl_up_ucm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_ucm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    uint32_t* sh32 = reinterpret_cast<uint32_t*>(shc);
    if (tid < active_threads) {
        uint64_t cin = 0;
        if (tid > 0) {
            UCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_ucm(excl, 0);
        }
        const int t8 = tid << 3;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (cin != 0) {
                const uint64_t val = static_cast<uint64_t>(d[m]) + cin;
                d[m] = static_cast<uint32_t>(val & mask);
                cin = val >> g;
            }
            sh32[swiz32_8_fast(t8 + m)] = d[m];
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    for (int k = tid; k < b_len; k += kCarryThreads) out_u32[b_start + k] = sh32[swiz32_8_fast(k)];
}

// Conv 3 (HALF-LENGTH m cyclic!): ZERO-BANK-CONFLICT SWIZ64 + COALESCED t_u32 loads & COALESCED out_u32 stores!
__global__ __launch_bounds__(128, 6) void crt_cyclic_add_carry_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ t_u32,
    uint32_t* __restrict__ out_u32, UCarryMap* __restrict__ block_maps,
    int m_len, int g) {
    const int b = blockIdx.x;
    const int b_start = b * kCarryBlockLimbs;
    if (b_start >= m_len) return;
    const int b_len = min(kCarryBlockLimbs, m_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = g2 + g;

    __shared__ uint64_t shc[kCarryBlockLimbs];
    __shared__ uint32_t sht[kCarryBlockLimbs]; // coalesced t_lo + t_hi (fits in 4 KB -> total 12 KB smem!)
    __shared__ uint64_t warp_tail[4][4];
    __shared__ UCarryMap warp_agg[4];

    for (int k = tid; k < b_len; k += kCarryThreads) {
        const int gi = b_start + k;
        shc[swiz64_fast(k)] = crt2_shoup_fast(r0[gi], r1[gi]);
        sht[swiz32_8_fast(k)] = t_u32[gi] + t_u32[m_len + gi]; // sum < 2^(g+1) <= 2^23, fits easily in uint32_t!
    }
    __syncthreads();

    uint64_t loc[8];
    uint64_t t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t8 = tid << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) loc[j] = shc[swiz64_fast(t8 + j)];
        t4 = loc[4]; t3 = loc[5]; t2 = loc[6]; t1 = loc[7];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1);
    uint64_t c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if (lane == 31 && tid < active_threads) {
        warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
    }
    __syncthreads();

    uint32_t d[8];
    UCarryMap mp{0, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) { int gi = b_start - off; if (gi < 0) gi += m_len; return crt2_shoup_fast(r0[gi], r1[gi]); };
            c4 = ld(4); c3 = ld(3); c2 = ld(2); c1 = ld(1);
        } else if (lane == 0) {
            c4 = warp_tail[warp - 1][0]; c3 = warp_tail[warp - 1][1];
            c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
        }
        const int t8 = tid << 3;
        const bool has_g3 = (g < 20);
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (has_g3 ? (c4 >> g3) : 0ull);
        uint64_t carry = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint64_t c0 = loc[j];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v + static_cast<uint64_t>(sht[swiz32_8_fast(t8 + j)]) + carry;
            d[j] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask) & (d[4] == mask) & (d[5] == mask) & (d[6] == mask) & (d[7] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        UCarryMap wa = (lane < num_warps) ? warp_agg[lane] : UCarryMap{0, UINT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            UCarryMap prev = shfl_up_ucm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_ucm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid < active_threads) {
        uint64_t cin = 0;
        if (tid > 0) {
            UCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_ucm(excl, 0);
        }
        const int t8 = tid << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cin != 0) {
                const uint64_t val = static_cast<uint64_t>(d[j]) + cin;
                d[j] = static_cast<uint32_t>(val & mask);
                cin = val >> g;
            }
            sht[swiz32_8_fast(t8 + j)] = d[j];
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    for (int k = tid; k < b_len; k += kCarryThreads) out_u32[b_start + k] = sht[swiz32_8_fast(k)];
}

// Single-block warp-shuffle block-carry-in resolver (supports up to 1024 blocks = 20M+ bits)!
template<bool CyclicWrap>
__global__ void resolve_unsigned_block_cin_kernel(
    const UCarryMap* __restrict__ block_maps,
    uint64_t* __restrict__ block_cin_out,
    int num_blocks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    __shared__ UCarryMap warp_agg[32];
    __shared__ uint64_t sh_wrap;

    UCarryMap v = (tid < num_blocks) ? block_maps[tid] : UCarryMap{0, UINT64_MAX};
    UCarryMap wscan = warp_scan_ucm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        UCarryMap wa = (lane < num_warps) ? warp_agg[lane] : UCarryMap{0, UINT64_MAX};
        wa = warp_scan_ucm(wa, lane);
        if (lane < num_warps) warp_agg[lane] = wa;
        if constexpr (CyclicWrap) {
            if (lane == num_warps - 1) {
                const uint64_t w1 = eval_ucm(wa, 0);
                const uint64_t w2 = eval_ucm(wa, w1);
                sh_wrap = w2;
            }
        }
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid < num_blocks) {
        const uint64_t wrap_in = CyclicWrap ? sh_wrap : 0ull;
        uint64_t cin = wrap_in;
        if (tid > 0) {
            UCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_ucm(excl, wrap_in);
        }
        block_cin_out[tid] = cin;
    }
}

// Parallel carry patcher: eliminates 1-thread serial loop across all-mask top padding blocks (~78 us -> ~2 us)!
__global__ __launch_bounds__(128, 6) void patch_unsigned_carry_kernel(
    uint32_t* __restrict__ out_u32,
    const uint64_t* __restrict__ block_cin,
    int out_len, int g) {
    const int b = blockIdx.x;
    const uint64_t cin0 = block_cin[b];
    if (cin0 == 0ull) return;
    const int b_start = b * kCarryBlockLimbs;
    if (b_start >= out_len) return;
    const int b_len = min(kCarryBlockLimbs, out_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;

    __shared__ uint32_t sh_carry_from_t0;
    __shared__ uint32_t sh_first_non_mask;

    if (tid == 0) {
        uint64_t c = cin0;
        for (int j = 0; j < 8 && c != 0ull; ++j) {
            const uint64_t v = static_cast<uint64_t>(out_u32[b_start + j]) + c;
            out_u32[b_start + j] = static_cast<uint32_t>(v & mask);
            c = v >> g;
        }
        sh_carry_from_t0 = static_cast<uint32_t>(c); // strictly 0 or 1 (cin0 < 2^32 < B^8)
        sh_first_non_mask = static_cast<uint32_t>(active_threads);
    }
    __syncthreads();

    if (sh_carry_from_t0 == 0u) return;

    uint32_t d[8];
    bool all_mask = true;
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d[j] = out_u32[base + j];
            all_mask &= (d[j] == mask);
        }
        if (!all_mask) atomicMin(&sh_first_non_mask, static_cast<uint32_t>(tid));
    }
    __syncthreads();

    const int stop_tid = static_cast<int>(sh_first_non_mask);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 3);
        if (tid < stop_tid) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = 0u;
        } else if (tid == stop_tid) {
            uint64_t c = sh_carry_from_t0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (c == 0ull) break;
                const uint64_t v = static_cast<uint64_t>(d[j]) + c;
                out_u32[base + j] = static_cast<uint32_t>(v & mask);
                c = v >> g;
            }
        }
    }
}

// Fast dual sub_mod_2N: given a, b in [0, 2*N), computes out = (a - b) mod N in [0, 2*N)!
// Also supports optional add_mode (a + b) mod 2N when SubB == false!
template<bool SubB>
__global__ __launch_bounds__(128, 6) void addsub_mod_2n_prepare_kernel(
    const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, const uint32_t* __restrict__ n2,
    uint32_t* __restrict__ y_out, uint32_t* __restrict__ z_out,
    SCarryMap* __restrict__ maps_y, SCarryMap* __restrict__ maps_z,
    int m_len, int g) {
    const int blk = blockIdx.x;
    const int b_start = blk * kCarryBlockLimbs;
    if (b_start >= m_len) return;
    const int b_len = min(kCarryBlockLimbs, m_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;

    __shared__ SCarryMap wy_agg[4], wz_agg[4];
    uint32_t dy[8], dz[8];
    SCarryMap my{0, INT64_MAX, INT64_MAX}, mz{0, INT64_MAX, INT64_MAX};

    if (tid < active_threads) {
        const int base = b_start + (tid << 3);
        int64_t cy = 0, cz = 0;
        bool y_all0 = true, y_allm = true, z_all0 = true, z_allm = true;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t ai = static_cast<int64_t>(a[base + j]);
            const int64_t bi = static_cast<int64_t>(b[base + j]);
            const int64_t n2i = static_cast<int64_t>(n2[base + j]);
            const int64_t vy = (SubB ? (ai - bi) : (ai + bi)) + cy;
            const int64_t vz = (SubB ? (ai - bi + n2i) : (ai + bi - n2i)) + cz;
            dy[j] = static_cast<uint32_t>(vy & static_cast<int64_t>(mask)); cy = vy >> g;
            dz[j] = static_cast<uint32_t>(vz & static_cast<int64_t>(mask)); cz = vz >> g;
            y_all0 &= (dy[j] == 0u); y_allm &= (dy[j] == mask);
            z_all0 &= (dz[j] == 0u); z_allm &= (dz[j] == mask);
        }
        // Incoming carry is strictly in {-1, 0, +1}!
        my = SCarryMap{cy - static_cast<int64_t>(y_all0),
                       y_all0 ? 0 : (y_allm ? 1 : INT64_MAX),
                       (y_all0 && y_allm) ? 1 : INT64_MAX};
        mz = SCarryMap{cz - static_cast<int64_t>(z_all0),
                       z_all0 ? 0 : (z_allm ? 1 : INT64_MAX),
                       (z_all0 && z_allm) ? 1 : INT64_MAX};
    }

    SCarryMap wsy = warp_scan_scm(my, lane), wsz = warp_scan_scm(mz, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) { wy_agg[warp] = wsy; wz_agg[warp] = wsz; }
    __syncthreads();

    if (warp == 0) {
        SCarryMap way = (lane < num_warps) ? wy_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        SCarryMap waz = (lane < num_warps) ? wz_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            SCarryMap py = shfl_up_scm(way, off), pz = shfl_up_scm(waz, off);
            if (lane >= off && lane < num_warps) { way = compose_scm(py, way); waz = compose_scm(pz, waz); }
        }
        if (lane < num_warps) { wy_agg[lane] = way; wz_agg[lane] = waz; }
    }
    __syncthreads();

    SCarryMap ty = (warp > 0 && tid < active_threads) ? compose_scm(wy_agg[warp - 1], wsy) : wsy;
    SCarryMap tz = (warp > 0 && tid < active_threads) ? compose_scm(wz_agg[warp - 1], wsz) : wsz;
    SCarryMap py = shfl_up_scm(ty, 1), pz = shfl_up_scm(tz, 1);
    if (tid < active_threads) {
        int64_t ciy = 0, ciz = 0;
        if (tid > 0) {
            ciy = eval_scm((lane == 0) ? wy_agg[warp - 1] : py, 0);
            ciz = eval_scm((lane == 0) ? wz_agg[warp - 1] : pz, 0);
        }
        const int base = b_start + (tid << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ciy != 0) { int64_t v = static_cast<int64_t>(dy[j]) + ciy; dy[j] = static_cast<uint32_t>(v & mask); ciy = v >> g; }
            if (ciz != 0) { int64_t v = static_cast<int64_t>(dz[j]) + ciz; dz[j] = static_cast<uint32_t>(v & mask); ciz = v >> g; }
            y_out[base + j] = dy[j];
            z_out[base + j] = dz[j];
        }
        if (tid == active_threads - 1) { maps_y[blk] = ty; maps_z[blk] = tz; }
    }
}

template<bool SubB>
__global__ void addsub_mod_2n_resolve_kernel(
    const SCarryMap* __restrict__ maps_y, const SCarryMap* __restrict__ maps_z,
    int32_t* __restrict__ block_cin_out, uint32_t* __restrict__ use_z_out, int num_blocks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    __shared__ SCarryMap wy_agg[32], wz_agg[32];
    __shared__ uint32_t sh_use_z;

    SCarryMap vy = (tid < num_blocks) ? maps_y[tid] : SCarryMap{0, INT64_MAX, INT64_MAX};
    SCarryMap vz = (tid < num_blocks) ? maps_z[tid] : SCarryMap{0, INT64_MAX, INT64_MAX};
    SCarryMap wsy = warp_scan_scm(vy, lane), wsz = warp_scan_scm(vz, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) { wy_agg[warp] = wsy; wz_agg[warp] = wsz; }
    __syncthreads();

    if (warp == 0) {
        SCarryMap way = (lane < num_warps) ? wy_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        SCarryMap waz = (lane < num_warps) ? wz_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        way = warp_scan_scm(way, lane); waz = warp_scan_scm(waz, lane);
        if (lane < num_warps) { wy_agg[lane] = way; wz_agg[lane] = waz; }
        if (lane == num_warps - 1) {
            // For SubB: y = a - b, z = a - b + 2N. Use z iff y < 0 (carry_out < 0).
            // For !SubB: y = a + b, z = a + b - 2N. Use z iff z >= 0 (carry_out >= 0).
            const uint32_t uz = SubB ? static_cast<uint32_t>(eval_scm(way, 0) < 0)
                                     : static_cast<uint32_t>(eval_scm(waz, 0) >= 0);
            sh_use_z = uz;
            *use_z_out = uz;
        }
    }
    __syncthreads();

    SCarryMap ty = (warp > 0 && tid < num_blocks) ? compose_scm(wy_agg[warp - 1], wsy) : wsy;
    SCarryMap tz = (warp > 0 && tid < num_blocks) ? compose_scm(wz_agg[warp - 1], wsz) : wsz;
    SCarryMap py = shfl_up_scm(ty, 1), pz = shfl_up_scm(tz, 1);
    if (tid < num_blocks) {
        int32_t cin = 0;
        if (tid > 0) {
            if (sh_use_z) cin = static_cast<int32_t>(eval_scm((lane == 0) ? wz_agg[warp - 1] : pz, 0));
            else          cin = static_cast<int32_t>(eval_scm((lane == 0) ? wy_agg[warp - 1] : py, 0));
        }
        block_cin_out[tid] = cin;
    }
}

__global__ __launch_bounds__(128, 6) void addsub_mod_2n_apply_kernel(
    const uint32_t* __restrict__ y_in, const uint32_t* __restrict__ z_in,
    const int32_t* __restrict__ block_cin, const uint32_t* __restrict__ use_z_ptr,
    uint32_t* __restrict__ out_u32, int m_len, int g) {
    const int blk = blockIdx.x;
    const int b_start = blk * kCarryBlockLimbs;
    if (b_start >= m_len) return;
    const int b_len = min(kCarryBlockLimbs, m_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;
    const uint32_t* src = (*use_z_ptr) ? z_in : y_in;
    const int32_t cin = block_cin[blk];

    uint32_t d[8];
    if (tid < active_threads) {
        const int base = b_start + (tid << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = src[base + j];
    }
    if (cin == 0) {
        if (tid < active_threads) {
            const int base = b_start + (tid << 3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = d[j];
        }
        return;
    }

    __shared__ uint32_t sh_first_stop;
    if (tid == 0) sh_first_stop = static_cast<uint32_t>(active_threads);
    __syncthreads();

    if (tid < active_threads) {
        bool prop = true;
        const uint32_t prop_val = (cin > 0) ? mask : 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) prop &= (d[j] == prop_val);
        if (!prop) atomicMin(&sh_first_stop, static_cast<uint32_t>(tid));
    }
    __syncthreads();

    if (tid < active_threads) {
        const int stop_tid = static_cast<int>(sh_first_stop);
        const int base = b_start + (tid << 3);
        if (tid < stop_tid) {
            const uint32_t fill = (cin > 0) ? 0u : mask;
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = fill;
        } else if (tid == stop_tid) {
            int64_t c = static_cast<int64_t>(cin);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (c != 0) {
                    const int64_t v = static_cast<int64_t>(d[j]) + c;
                    d[j] = static_cast<uint32_t>(v & static_cast<int64_t>(mask));
                    c = v >> g;
                }
                out_u32[base + j] = d[j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = d[j];
        }
    }
}

__global__ void zero_tail_kernel(uint32_t* dst, int from, int to) {
    const int i = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < to) dst[i] = 0u;
}

__global__ void check_all_zero_kernel(const uint32_t* a, int m_len, uint32_t* nonzero_flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m_len && a[i] != 0u) atomicOr(nonzero_flag, 1u);
}

// ==================== REUSABLE NTT PLAN (SUPPORTS BOTH FULL 2m AND HALF m!) ====================
struct StagePlan {
    int radix, unit_log, groups;
    uint32_t *w_fwd0 = nullptr, *w_fwd1 = nullptr, *w_inv0 = nullptr, *w_inv1 = nullptr;
};

static int bitrev_small(int v, int bits) {
    int r = 0; for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1); v >>= 1; } return r;
}
static std::vector<uint32_t> make_1root_mont(int len, int count, uint32_t p, uint32_t prim_g, bool inv) {
    uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inv) wl = pow_mod_host(wl, p - 2ull, p);
    std::vector<uint32_t> tab(count); uint64_t cur = 1;
    for (int j = 0; j < count; ++j) { tab[j] = to_mont_host(static_cast<uint32_t>(cur), p); cur = (cur * wl) % p; }
    return tab;
}
static std::vector<uint2> make_shoup_radix_twiddles(int radix, int unit, uint32_t p, uint32_t prim_g, bool inv) {
    const int len = radix * unit;
    uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inv) wl = pow_mod_host(wl, p - 2ull, p);
    const int rbits = (radix == 16) ? 4 : (radix == 8) ? 3 : (radix == 4) ? 2 : 1;
    std::vector<uint2> tab(static_cast<size_t>(radix - 1) * unit);
    std::vector<uint32_t> wj(unit); uint64_t cur = 1;
    for (int j = 0; j < unit; ++j) { wj[j] = static_cast<uint32_t>(cur); cur = (cur * wl) % p; }
    for (int t = 1; t < radix; ++t) {
        const int exp = bitrev_small(t, rbits);
        for (int j = 0; j < unit; ++j) {
            const uint32_t w = pow_mod_host(wj[j], exp, p);
            tab[static_cast<size_t>(t - 1) * unit + j] = make_uint2(w, shoup_host(w, p));
        }
    }
    return tab;
}
static std::vector<uint2> make_small_pyramid_twiddles(int tile_log, uint32_t p, uint32_t prim_g, bool inv) {
    std::vector<uint2> tab((1 << tile_log) - 1);
    for (int st = 1; st <= tile_log; ++st) {
        const int len = 1 << st, half = len >> 1;
        uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
        if (inv) wl = pow_mod_host(wl, p - 2ull, p);
        uint64_t cur = 1;
        for (int j = 0; j < half; ++j) {
            const uint32_t w = static_cast<uint32_t>(cur);
            tab[half - 1 + j] = make_uint2(w, shoup_host(w, p));
            cur = (cur * wl) % p;
        }
    }
    return tab;
}

struct NttPlan {
    int outer_m = 1, pow2_log = 5, len = 32, tile_log = 5;
    int top_fuse_G = 0; // 4..8 when fused 3-pass top group is active, else 0
    bool outer_radix6 = false;
    uint2 scale_inv0{}, scale_inv1{}, unscale_inv0{}, unscale_inv1{};
    uint32_t *outer_fwd0 = nullptr, *outer_fwd1 = nullptr, *outer_inv0 = nullptr, *outer_inv1 = nullptr;
    // Fused top-group tiny L1/L2 twiddles (<= 32 KB total!)
    uint32_t *rad_col_f0 = nullptr, *rad_col_f1 = nullptr, *rad_col_i0 = nullptr, *rad_col_i1 = nullptr;
    uint32_t *rad_row_f0 = nullptr, *rad_row_f1 = nullptr, *rad_row_i0 = nullptr, *rad_row_i1 = nullptr;
    uint2    *top_tw_f0  = nullptr, *top_tw_f1  = nullptr, *top_tw_i0  = nullptr, *top_tw_i1  = nullptr;
    uint32_t *col_w1_f0  = nullptr, *col_w1_f1  = nullptr, *col_w1_i0  = nullptr, *col_w1_i1  = nullptr;
    std::vector<StagePlan> stages;
    uint2 *tile_fwd_hi0 = nullptr, *tile_fwd_hi1 = nullptr, *tile_fwd_lo0 = nullptr, *tile_fwd_lo1 = nullptr;
    uint2 *tile_inv_lo0 = nullptr, *tile_inv_lo1 = nullptr, *tile_inv_hi0 = nullptr, *tile_inv_hi1 = nullptr;
    uint2 *small_fwd0 = nullptr, *small_fwd1 = nullptr, *small_inv0 = nullptr, *small_inv1 = nullptr;

    void init(int om, int s, std::vector<void*>& allocs) {
        outer_m = om; pow2_log = s; len = om * (1 << s);
        top_fuse_G = 0;
        const bool allow_topfuse = !(std::getenv("FAST_NO_TOPFUSE") && std::atoi(std::getenv("FAST_NO_TOPFUSE")) != 0);
        auto max_fused_G = [](int r) { return (r == 1) ? 8 : (r == 3) ? 7 : 6; };

        if (s >= 11) {
            int sm_count = 32;
            { int dev = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&pr, dev) == cudaSuccess) sm_count = pr.multiProcessorCount; }
            const int min_len_t12 = (sm_count >= 80) ? (1 << 19) : (1 << 18);
            if (allow_topfuse && s >= 16 && ((om << s) >= min_len_t12) && (s - 12) >= 4 && (s - 12) <= max_fused_G(om)) {
                tile_log = 12;
            } else if (allow_topfuse && (s - 11) >= 4 && (s - 11) <= max_fused_G(om)) {
                tile_log = 11;
            } else if (s >= 12 && ((om << s) >= min_len_t12) && om == 3 && ((s - 12) % 4) == 1) {
                tile_log = 12;
            } else {
                tile_log = 11;
            }
            if (const char* ft = std::getenv("FAST_FORCE_TILE_LOG")) {
                const int v = std::atoi(ft);
                if ((v == 11 || v == 12) && v <= s) tile_log = v;
            }
        } else {
            tile_log = s;
        }
        const int Gu = s - tile_log;
        if (allow_topfuse && (tile_log == 11 || tile_log == 12) && Gu >= 4 && Gu <= max_fused_G(om)) {
            top_fuse_G = Gu;
        }
        outer_radix6 = (top_fuse_G == 0) && (om == 3) && (s > tile_log) && (((s - tile_log) % 4) == 1);

        auto up_w = [&](const std::vector<uint32_t>& v) {
            uint32_t* p = nullptr; ck(cudaMalloc(&p, v.size() * 4), "ntt w");
            allocs.push_back(p);
            ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "ntt w cp");
            return p;
        };
        auto up_tw2 = [&](const std::vector<uint2>& v) {
            uint2* p = nullptr; ck(cudaMalloc(&p, v.size() * 8), "ntt tw2");
            allocs.push_back(p);
            ck(cudaMemcpy(p, v.data(), v.size() * 8, cudaMemcpyHostToDevice), "ntt tw2 cp");
            return p;
        };

        const uint32_t inv0 = pow_mod_host(static_cast<uint32_t>(len), kP0 - 2u, kP0);
        const uint32_t inv1 = pow_mod_host(static_cast<uint32_t>(len), kP1 - 2u, kP1);
        const uint32_t sc0 = to_mont_host(inv0, kP0), sc1 = to_mont_host(inv1, kP1);
        scale_inv0 = make_uint2(sc0, shoup_host(sc0, kP0));
        scale_inv1 = make_uint2(sc1, shoup_host(sc1, kP1));
        const uint32_t invR0 = pow_mod_host(static_cast<uint32_t>((1ull << 32) % kP0), kP0 - 2u, kP0);
        const uint32_t invR1 = pow_mod_host(static_cast<uint32_t>((1ull << 32) % kP1), kP1 - 2u, kP1);
        const uint32_t us0 = static_cast<uint32_t>((static_cast<uint64_t>(len) * invR0) % kP0);
        const uint32_t us1 = static_cast<uint32_t>((static_cast<uint64_t>(len) * invR1) % kP1);
        unscale_inv0 = make_uint2(us0, shoup_host(us0, kP0));
        unscale_inv1 = make_uint2(us1, shoup_host(us1, kP1));

        if (top_fuse_G > 0) {
            const int Q = 1 << top_fuse_G, RL = Q >> 4, S = 1 << tile_log, Pm = Q * S;
            if (outer_m > 1) {
                rad_col_f0 = up_w(make_1root_mont(len, S, kP0, kG0, false));
                rad_col_f1 = up_w(make_1root_mont(len, S, kP1, kG1, false));
                rad_col_i0 = up_w(make_1root_mont(len, S, kP0, kG0, true));
                rad_col_i1 = up_w(make_1root_mont(len, S, kP1, kG1, true));
                // rad_row[row] = (w_P^S)^row = w_{R*Q}^row (order R*Q = len / S)
                rad_row_f0 = up_w(make_1root_mont(len / S, Q, kP0, kG0, false));
                rad_row_f1 = up_w(make_1root_mont(len / S, Q, kP1, kG1, false));
                rad_row_i0 = up_w(make_1root_mont(len / S, Q, kP0, kG0, true));
                rad_row_i1 = up_w(make_1root_mont(len / S, Q, kP1, kG1, true));
            }
            if (RL > 1) {
                top_tw_f0 = up_tw2(make_shoup_radix_twiddles(16, RL, kP0, kG0, false));
                top_tw_f1 = up_tw2(make_shoup_radix_twiddles(16, RL, kP1, kG1, false));
                top_tw_i0 = up_tw2(make_shoup_radix_twiddles(16, RL, kP0, kG0, true));
                top_tw_i1 = up_tw2(make_shoup_radix_twiddles(16, RL, kP1, kG1, true));
            }
            col_w1_f0 = up_w(make_1root_mont(Pm, S, kP0, kG0, false));
            col_w1_f1 = up_w(make_1root_mont(Pm, S, kP1, kG1, false));
            col_w1_i0 = up_w(make_1root_mont(Pm, S, kP0, kG0, true));
            col_w1_i1 = up_w(make_1root_mont(Pm, S, kP1, kG1, true));
        } else {
            int st = pow2_log;
            if (outer_m > 1) {
                const int n2 = 1 << pow2_log;
                outer_fwd0 = up_w(make_1root_mont(len, n2, kP0, kG0, false));
                outer_fwd1 = up_w(make_1root_mont(len, n2, kP1, kG1, false));
                outer_inv0 = up_w(make_1root_mont(len, n2, kP0, kG0, true));
                outer_inv1 = up_w(make_1root_mont(len, n2, kP1, kG1, true));
                if (outer_radix6) st -= 1;
            }
            const bool prefer16 = ((st - tile_log) % 3) != 0;
            auto add_st = [&](int r, int shift) {
                StagePlan sp{r, st - shift, len / r};
                const int slen = 1 << st, unit = 1 << sp.unit_log;
                sp.w_fwd0 = up_w(make_1root_mont(slen, unit, kP0, kG0, false));
                sp.w_fwd1 = up_w(make_1root_mont(slen, unit, kP1, kG1, false));
                sp.w_inv0 = up_w(make_1root_mont(slen, unit, kP0, kG0, true));
                sp.w_inv1 = up_w(make_1root_mont(slen, unit, kP1, kG1, true));
                stages.push_back(sp);
                st -= shift;
            };
            if (prefer16) while (st - 4 >= tile_log) add_st(16, 4);
            while (st - 3 >= tile_log) add_st(8, 3);
            while (st - 2 >= tile_log) add_st(4, 2);
            while (st - 1 >= tile_log) add_st(2, 1);
        }

        if (tile_log == 11 || tile_log == 12) {
            const int u_hi = 1 << (tile_log - 4), u_lo = 1 << (tile_log - 8);
            tile_fwd_hi0 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, false));
            tile_fwd_hi1 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, false));
            tile_fwd_lo0 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, false));
            tile_fwd_lo1 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, false));
            tile_inv_lo0 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, true));
            tile_inv_lo1 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, true));
            tile_inv_hi0 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, true));
            tile_inv_hi1 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, true));
        } else {
            small_fwd0 = up_tw2(make_small_pyramid_twiddles(tile_log, kP0, kG0, false));
            small_fwd1 = up_tw2(make_small_pyramid_twiddles(tile_log, kP1, kG1, false));
            small_inv0 = up_tw2(make_small_pyramid_twiddles(tile_log, kP0, kG0, true));
            small_inv1 = up_tw2(make_small_pyramid_twiddles(tile_log, kP1, kG1, true));
        }
    }

    template<int FirstMode, int G, int R>
    void go_top_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1, int active, cudaStream_t stream) const {
        const dim3 gr((1 << tile_log) >> 5, 2);
        const int th = (1 << (G - 4)) * 32 * R;
        ntt_top_fused_dif_kernel<G, R, FirstMode><<<gr, th, 0, stream>>>(
            u32_src, dst0, dst1, rad_col_f0, rad_col_f1, rad_row_f0, rad_row_f1,
            top_tw_f0, top_tw_f1, col_w1_f0, col_w1_f1, tile_log, active);
    }

    template<int G, int R>
    void go_top_dit(uint32_t* dst0, uint32_t* dst1, cudaStream_t stream) const {
        const dim3 gr((1 << tile_log) >> 5, 2);
        const int th = (1 << (G - 4)) * 32 * R;
        ntt_top_fused_dit_kernel<G, R><<<gr, th, 0, stream>>>(
            dst0, dst1, rad_col_i0, rad_col_i1, rad_row_i0, rad_row_i1,
            top_tw_i0, top_tw_i1, col_w1_i0, col_w1_i1, tile_log);
    }

    template<int FirstMode>
    void launch_outer_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          int active, bool& consumed, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            consumed = true;
            if (outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 1>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) go_top_dif<FirstMode, 5, 1>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 6) go_top_dif<FirstMode, 6, 1>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 7) go_top_dif<FirstMode, 7, 1>(u32_src, dst0, dst1, active, stream);
                else                      go_top_dif<FirstMode, 8, 1>(u32_src, dst0, dst1, active, stream);
            } else if (outer_m == 3) {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 3>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) go_top_dif<FirstMode, 5, 3>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 6) go_top_dif<FirstMode, 6, 3>(u32_src, dst0, dst1, active, stream);
                else                      go_top_dif<FirstMode, 7, 3>(u32_src, dst0, dst1, active, stream);
            } else {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 5>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) go_top_dif<FirstMode, 5, 5>(u32_src, dst0, dst1, active, stream);
                else                      go_top_dif<FirstMode, 6, 5>(u32_src, dst0, dst1, active, stream);
            }
            return;
        }
        const int th = 256;
        auto gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        consumed = false;
        if (outer_radix6) {
            const int U = 1 << (pow2_log - 1);
            ntt_radix6_dif_kernel<FirstMode><<<dim3(gx(U), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, U, active);
            consumed = true;
        } else if (outer_m == 3) {
            const int n2 = 1 << pow2_log;
            ntt_radix3_dif_kernel<FirstMode><<<dim3(gx(n2), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, active);
            consumed = true;
        } else if (outer_m == 5) {
            const int n2 = 1 << pow2_log;
            ntt_radix5_dif_kernel<FirstMode><<<dim3(gx(n2), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, active);
            consumed = true;
        }
        for (const auto& sp : stages) {
            const dim3 gr(gx(sp.groups), 2);
            if (!consumed) {
                if (sp.radix == 16) ntt_radix16_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else ntt_radix2_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                consumed = true;
            } else {
                if (sp.radix == 16) ntt_radix16_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else ntt_radix2_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
            }
        }
    }

    template<bool Square, bool DifOnly, int TileInputMode>
    void launch_tile_mode(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          const uint32_t* mul0, const uint32_t* mul1,
                          int active, cudaStream_t stream) const {
        const dim3 gr(len >> tile_log, 2);
        auto go_small = [&](auto tag) {
            constexpr int TL = decltype(tag)::value;
            ntt_small_tile_kernel<TL, Square, DifOnly, TileInputMode><<<gr, 1 << (TL - 1), 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, small_fwd0, small_fwd1, small_inv0, small_inv1,
                scale_inv0, scale_inv1, active);
        };
        if (tile_log == 11) {
            ntt_tile2048_kernel<Square, DifOnly, TileInputMode><<<gr, 128, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 12) {
            ntt_tile4096_kernel<Square, DifOnly, TileInputMode><<<gr, 256, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 10) go_small(std::integral_constant<int, 10>{});
        else if (tile_log == 9)    go_small(std::integral_constant<int, 9>{});
        else if (tile_log == 8)    go_small(std::integral_constant<int, 8>{});
        else if (tile_log == 7)    go_small(std::integral_constant<int, 7>{});
        else if (tile_log == 6)    go_small(std::integral_constant<int, 6>{});
        else                       go_small(std::integral_constant<int, 5>{});
    }

    void launch_outer_dit(uint32_t* dst0, uint32_t* dst1, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            if (outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dit<4, 1>(dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dit<5, 1>(dst0, dst1, stream);
                else if (top_fuse_G == 6) go_top_dit<6, 1>(dst0, dst1, stream);
                else if (top_fuse_G == 7) go_top_dit<7, 1>(dst0, dst1, stream);
                else                      go_top_dit<8, 1>(dst0, dst1, stream);
            } else if (outer_m == 3) {
                if (top_fuse_G == 4)      go_top_dit<4, 3>(dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dit<5, 3>(dst0, dst1, stream);
                else if (top_fuse_G == 6) go_top_dit<6, 3>(dst0, dst1, stream);
                else                      go_top_dit<7, 3>(dst0, dst1, stream);
            } else {
                if (top_fuse_G == 4)      go_top_dit<4, 5>(dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dit<5, 5>(dst0, dst1, stream);
                else                      go_top_dit<6, 5>(dst0, dst1, stream);
            }
            return;
        }
        const int th = 256;
        auto gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const dim3 gr(gx(sp.groups), 2);
            if (sp.radix == 16) ntt_radix16_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            else if (sp.radix == 8) ntt_radix8_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            else if (sp.radix == 4) ntt_radix4_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            else ntt_radix2_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
        }
        if (outer_radix6) {
            const int U = 1 << (pow2_log - 1);
            ntt_radix6_dit_kernel<<<dim3(gx(U), 2), th, 0, stream>>>(dst0, dst1, outer_inv0, outer_inv1, U);
        } else if (outer_m == 3) {
            const int n2 = 1 << pow2_log;
            ntt_radix3_dit_kernel<<<dim3(gx(n2), 2), th, 0, stream>>>(dst0, dst1, outer_inv0, outer_inv1, n2);
        } else if (outer_m == 5) {
            const int n2 = 1 << pow2_log;
            ntt_radix5_dit_kernel<<<dim3(gx(n2), 2), th, 0, stream>>>(dst0, dst1, outer_inv0, outer_inv1, n2);
        }
    }

    template<int FirstMode>
    void cache(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1, int active, cudaStream_t stream) const {
        bool consumed = false;
        launch_outer_dif<FirstMode>(u32_src, dst0, dst1, active, consumed, stream);
        if (consumed) launch_tile_mode<false, true, 0>(nullptr, dst0, dst1, nullptr, nullptr, active, stream);
        else          launch_tile_mode<false, true, FirstMode>(u32_src, dst0, dst1, nullptr, nullptr, active, stream);
    }

    template<bool Square, int FirstMode>
    void convolve(const uint32_t* u32_src, uint32_t* r0, uint32_t* r1,
                  const uint32_t* mul0, const uint32_t* mul1, int active, cudaStream_t stream) const {
        bool consumed = false;
        launch_outer_dif<FirstMode>(u32_src, r0, r1, active, consumed, stream);
        if (consumed) launch_tile_mode<Square, false, 0>(nullptr, r0, r1, mul0, mul1, active, stream);
        else          launch_tile_mode<Square, false, FirstMode>(u32_src, r0, r1, mul0, mul1, active, stream);
        launch_outer_dit(r0, r1, stream);
    }

    // Zero-DIF square directly from already-cached forward NTT (mul0, mul1) -> skips ENTIRE forward NTT!
    bool convolve_cached_sq(uint32_t* r0, uint32_t* r1,
                            const uint32_t* mul0, const uint32_t* mul1, cudaStream_t stream) const {
        if (tile_log != 11 && tile_log != 12) return false;
        const dim3 gr(len >> tile_log, 2);
        if (tile_log == 11) {
            ntt_tile2048_cached_sq_kernel<<<gr, 128, 0, stream>>>(
                r0, r1, mul0, mul1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, unscale_inv0, unscale_inv1);
        } else {
            ntt_tile4096_cached_sq_kernel<<<gr, 256, 0, stream>>>(
                r0, r1, mul0, mul1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, unscale_inv0, unscale_inv1);
        }
        launch_outer_dit(r0, r1, stream);
        return true;
    }
};

// Host conversions between Boost cpp_int Z and base-2^g uint32_t limbs!
static std::vector<uint32_t> z_to_limbs(const Z& z, int g, int count) {
    std::vector<uint32_t> out(count, 0);
    if (z == 0) return out;
    std::vector<uint8_t> bytes;
    export_bits(z, std::back_inserter(bytes), 8, false);
    const uint32_t mask = (1u << g) - 1u;
    uint64_t acc = 0; int ab = 0; int idx = 0;
    for (uint8_t b : bytes) {
        acc |= static_cast<uint64_t>(b) << ab;
        ab += 8;
        while (ab >= g && idx < count) {
            out[idx++] = static_cast<uint32_t>(acc & mask);
            acc >>= g; ab -= g;
        }
    }
    if (ab > 0 && idx < count) out[idx++] = static_cast<uint32_t>(acc & mask);
    return out;
}

static Z limbs_to_z(const std::vector<uint32_t>& limbs, int g) {
    const size_t total_bits = limbs.size() * static_cast<size_t>(g);
    std::vector<uint8_t> bytes((total_bits + 7) / 8, 0);
    uint64_t acc = 0; int ab = 0; size_t pos = 0;
    for (uint32_t d : limbs) {
        acc |= static_cast<uint64_t>(d) << ab;
        ab += g;
        while (ab >= 8) { bytes[pos++] = static_cast<uint8_t>(acc & 0xFFu); acc >>= 8; ab -= 8; }
    }
    if (ab > 0) bytes[pos++] = static_cast<uint8_t>(acc & 0xFFu);
    while (pos > 1 && bytes[pos - 1] == 0) --pos;
    Z z = 0;
    import_bits(z, bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(pos), 8, false);
    return z;
}

static Z mod_inverse_host(const Z& a_in, const Z& n, bool& ok) {
    Z a = mod(a_in, n);
    if (a == 0) { ok = false; return 0; }
    Z t = 0, newt = 1, r = n, newr = a;
    while (newr != 0) {
        Z q = r / newr;
        Z tmp_t = t - q * newt; t = newt; newt = tmp_t;
        Z tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (r != 1) { ok = false; return 0; }
    if (t < 0) t += n;
    ok = true;
    return t;
}

} // namespace

// ==================== CudaMod::Impl ====================
struct CudaMod::Impl {
    Z modulus, R_val;
    int g = 16, m = 32, len = 64;
    int nb_m = 1, nb_2m = 1;
    cudaStream_t stream = cudaStreamPerThread;
    double squareMilliseconds = 0.0;

    NttPlan ntt_full, ntt_half;
    std::vector<void*> allocs;

    // Device buffers
    uint32_t *r0 = nullptr, *r1 = nullptr;
    uint32_t *fi0 = nullptr, *fi1 = nullptr;      // cached NTT_full(N')
    uint32_t *hn0 = nullptr, *hn1 = nullptr;      // cached NTT_half(N)
    uint32_t *fn0 = nullptr, *fn1 = nullptr;      // cached NTT_full(N) (used in setup)
    uint32_t *fr2_0 = nullptr, *fr2_1 = nullptr;  // cached NTT_full(R^2 mod N)
    uint32_t *cmul0 = nullptr, *cmul1 = nullptr;  // scratch cached multiplier
    uint32_t *t_u32 = nullptr;                    // 2*m limbs for T = X*Y
    uint32_t *q_u32 = nullptr;                    // m limbs for q
    uint32_t *d_a = nullptr, *d_b = nullptr;      // general operands (m limbs)
    uint32_t *d_n2 = nullptr, *d_zero = nullptr;  // 2*N and 0 (m limbs) for sub_mod_2N
    uint32_t *d_one_m = nullptr;                  // R mod N (m limbs)
    uint32_t *d_neg1_m = nullptr;                 // N - (R mod N) (m limbs)
    uint32_t *d_sub_y = nullptr, *d_sub_z = nullptr;
    UCarryMap* u_maps = nullptr;
    uint64_t* u_cin = nullptr;
    SCarryMap *s_maps_y = nullptr, *s_maps_z = nullptr;
    int32_t* s_cin = nullptr;
    uint32_t* d_flag = nullptr;

    cudaGraph_t g_sq = nullptr, g_mul = nullptr;
    cudaGraphExec_t e_sq = nullptr, e_mul = nullptr;
    cudaGraph_t g_sq4 = nullptr, g_sq8 = nullptr, g_sq16 = nullptr, g_sq64 = nullptr;
    cudaGraphExec_t e_sq4 = nullptr, e_sq8 = nullptr, e_sq16 = nullptr, e_sq64 = nullptr;

    void ensure_sq_chain_graphs(unsigned need_bits) {
        auto cap_n = [&](int n, cudaGraph_t& g, cudaGraphExec_t& e) {
            if (e) return;
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap sqN");
            for (int i = 0; i < n; ++i) mont(d_a, d_a, d_a, true, 1u);
            ck(cudaStreamEndCapture(stream, &g), "end sqN");
            ck(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0), "inst sqN");
        };
        if (need_bits >= 16) cap_n(4, g_sq4, e_sq4);
        if (need_bits >= 32) cap_n(8, g_sq8, e_sq8);
        if (need_bits >= 64) cap_n(16, g_sq16, e_sq16);
        if (need_bits >= 256) cap_n(64, g_sq64, e_sq64);
    }

    // Persistent lazy-allocated Lucas GPU registers (reused across all Morrison tree branches!)
    bool lucas_ready = false;
    uint32_t *ld_u = nullptr, *ld_v = nullptr, *ld_qk = nullptr;
    uint32_t *ld_v0 = nullptr, *ld_v1 = nullptr;
    uint32_t *ld_p = nullptr, *ld_pneg = nullptr, *ld_t0 = nullptr, *ld_t1 = nullptr;
    uint32_t *ld_2pos = nullptr, *ld_2neg = nullptr, *ld_pq = nullptr, *ld_2qk = nullptr;
    uint32_t *ld_hu0_c0 = nullptr, *ld_hu0_c1 = nullptr;
    uint32_t *ld_hv0_c0 = nullptr, *ld_hv0_c1 = nullptr;
    uint32_t *ld_hdu0_c0 = nullptr, *ld_hdu0_c1 = nullptr;
    uint32_t *ld_qb_c0 = nullptr, *ld_qb_c1 = nullptr;
    void ensure_lucas_scratch() {
        if (lucas_ready) return;
        ld_u = dmalloc<uint32_t>(m); ld_v = dmalloc<uint32_t>(m); ld_qk = dmalloc<uint32_t>(m);
        ld_v0 = dmalloc<uint32_t>(m); ld_v1 = dmalloc<uint32_t>(m);
        ld_p = dmalloc<uint32_t>(m); ld_pneg = dmalloc<uint32_t>(m);
        ld_t0 = dmalloc<uint32_t>(m); ld_t1 = dmalloc<uint32_t>(m);
        ld_2pos = dmalloc<uint32_t>(m); ld_2neg = dmalloc<uint32_t>(m);
        ld_pq = dmalloc<uint32_t>(m); ld_2qk = dmalloc<uint32_t>(m);
        ld_hu0_c0 = dmalloc<uint32_t>(len); ld_hu0_c1 = dmalloc<uint32_t>(len);
        ld_hv0_c0 = dmalloc<uint32_t>(len); ld_hv0_c1 = dmalloc<uint32_t>(len);
        ld_hdu0_c0 = dmalloc<uint32_t>(len); ld_hdu0_c1 = dmalloc<uint32_t>(len);
        ld_qb_c0 = dmalloc<uint32_t>(len); ld_qb_c1 = dmalloc<uint32_t>(len);
        encode(ld_2pos, Z(2) % modulus);
        encode(ld_2neg, modulus - (Z(2) % modulus));
        lucas_ready = true;
    }

    template<typename T>
    T* dmalloc(size_t count) {
        T* p = nullptr;
        ck(cudaMalloc(&p, count * sizeof(T)), "dmalloc");
        allocs.push_back(p);
        return p;
    }

    int rth(int nb) const { return std::max(32, std::min(1024, ((nb + 31) / 32) * 32)); }

    // Full 2m-length product mod R = B^m (used for GPU Newton inverse setup)
    void full_mul_mod_R(const uint32_t* x_u32, const uint32_t* c0, const uint32_t* c1,
                        uint32_t* out_u32, uint32_t add0 = 0) {
        ntt_full.convolve<false, 1>(x_u32, r0, r1, c0, c1, m, stream);
        crt_linear_scale_carry_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
            r0, r1, out_u32, u_maps, 2 * m - 1, m, g, 1u, add0);
        if (nb_m > 1) {
            resolve_unsigned_block_cin_kernel<false><<<1, rth(nb_m), 0, stream>>>(
                u_maps, u_cin, nb_m);
            patch_unsigned_carry_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
                out_u32, u_cin, m, g);
        }
    }

    // Core 2.5-Convolution Half-Length Redundant Montgomery Multiply/Square!
    // Given x, y in [0, 2*N) and scale_a in [1, 2^31-1]:
    //   Computes out = (x * y * scale_a * R^-1) mod N, guaranteed in [0, 2*N)!
    // If cached0 != nullptr, uses pre-transformed y in (cached0, cached1)!
    void mont(const uint32_t* x, const uint32_t* y, uint32_t* out,
              bool square = false, uint32_t scale_a = 1u,
              const uint32_t* cached0 = nullptr, const uint32_t* cached1 = nullptr) {
        // Conv 1 (length 2*m): T = x * y * scale_a
        if (square && cached0 != nullptr && ntt_full.convolve_cached_sq(r0, r1, cached0, cached1, stream)) {
            // Reused pre-cached forward NTT directly!
        } else if (square) {
            ntt_full.convolve<true, 1>(x, r0, r1, nullptr, nullptr, m, stream);
        } else if (cached0 != nullptr) {
            ntt_full.convolve<false, 1>(x, r0, r1, cached0, cached1, m, stream);
        } else {
            ntt_full.cache<1>(y, cmul0, cmul1, m, stream);
            ntt_full.convolve<false, 1>(x, r0, r1, cmul0, cmul1, m, stream);
        }
        crt_linear_scale_carry_kernel<<<nb_2m, kCarryThreads, 0, stream>>>(
            r0, r1, t_u32, u_maps, 2 * m - 1, 2 * m, g, scale_a, 0u);
        if (nb_2m > 1) {
            resolve_unsigned_block_cin_kernel<false><<<1, rth(nb_2m), 0, stream>>>(
                u_maps, u_cin, nb_2m);
            patch_unsigned_carry_kernel<<<nb_2m, kCarryThreads, 0, stream>>>(
                t_u32, u_cin, 2 * m, g);
        }

        // Conv 2 (length 2*m): q = (T_lo * N') mod R (only carry low m limbs!)
        ntt_full.convolve<false, 1>(t_u32, r0, r1, fi0, fi1, m, stream);
        crt_linear_scale_carry_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
            r0, r1, q_u32, u_maps, 2 * m - 1, m, g, 1u, 0u);
        if (nb_m > 1) {
            resolve_unsigned_block_cin_kernel<false><<<1, rth(nb_m), 0, stream>>>(
                u_maps, u_cin, nb_m);
            patch_unsigned_carry_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
                q_u32, u_cin, m, g);
        }

        // Conv 3 (HALF-LENGTH m cyclic!): S = (q * N + T_lo + T_hi) mod (R - 1)
        ntt_half.convolve<false, 2>(q_u32, r0, r1, hn0, hn1, m, stream);
        crt_cyclic_add_carry_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
            r0, r1, t_u32, out, u_maps, m, g);
        resolve_unsigned_block_cin_kernel<true><<<1, rth(nb_m), 0, stream>>>(
            u_maps, u_cin, nb_m);
        patch_unsigned_carry_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
            out, u_cin, m, g);
    }

    // Fast redundant sub_mod_2N: out = (a - b) mod N in [0, 2*N)
    void sub_mod_2n(const uint32_t* a, const uint32_t* b, uint32_t* out) {
        addsub_mod_2n_prepare_kernel<true><<<nb_m, kCarryThreads, 0, stream>>>(
            a, b, d_n2, d_sub_y, d_sub_z, s_maps_y, s_maps_z, m, g);
        addsub_mod_2n_resolve_kernel<true><<<1, rth(nb_m), 0, stream>>>(
            s_maps_y, s_maps_z, s_cin, d_flag, nb_m);
        addsub_mod_2n_apply_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
            d_sub_y, d_sub_z, s_cin, d_flag, out, m, g);
    }

    void add_mod_2n(const uint32_t* a, const uint32_t* b, uint32_t* out) {
        addsub_mod_2n_prepare_kernel<false><<<nb_m, kCarryThreads, 0, stream>>>(
            a, b, d_n2, d_sub_y, d_sub_z, s_maps_y, s_maps_z, m, g);
        addsub_mod_2n_resolve_kernel<false><<<1, rth(nb_m), 0, stream>>>(
            s_maps_y, s_maps_z, s_cin, d_flag, nb_m);
        addsub_mod_2n_apply_kernel<<<nb_m, kCarryThreads, 0, stream>>>(
            d_sub_y, d_sub_z, s_cin, d_flag, out, m, g);
    }

    void put_raw(uint32_t* dst, const Z& z) {
        auto h = z_to_limbs(z, g, m);
        ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(m) * 4, cudaMemcpyHostToDevice, stream), "put_raw");
    }

    void encode(uint32_t* dst, const Z& z) {
        put_raw(dst, mod(z, modulus));
        mont(dst, nullptr, dst, false, 1u, fr2_0, fr2_1);
    }

    Z get_raw(const uint32_t* src) {
        std::vector<uint32_t> h(m);
        ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToHost, stream), "get_raw");
        ck(cudaStreamSynchronize(stream), "get_raw sync");
        return limbs_to_z(h, g);
    }

    Z decode(const uint32_t* src) {
        // Multiply src by ordinary 1 -> mont(src, 1) = src * R^-1 mod N (in [0, 2*N))!
        // Use d_b = {1, 0, ..., 0}
        ck(cudaMemsetAsync(d_b, 0, static_cast<size_t>(m) * 4, stream), "dec clr");
        uint32_t one = 1u;
        ck(cudaMemcpyAsync(d_b, &one, 4, cudaMemcpyHostToDevice, stream), "dec 1");
        mont(src, d_b, d_a);
        Z v = get_raw(d_a);
        return v >= modulus ? (v - modulus) : v;
    }

    Impl(const Z& N, int device) : modulus(N) {
        if (N < 3 || (N & 1) == 0)
            throw std::runtime_error("CUDA Montgomery modulus must be odd and >=3");
        const unsigned nbits = bits(N);
        if (nbits > 4194304)
            throw std::runtime_error("CUDA maximum is 4194304 bits");
        ck(cudaSetDevice(device), "cudaSetDevice");

        // Select optimal (g, outer_m, s) minimizing L_half = m = outer_m * 2^s >= ceil((nbits + 34) / g)
        int best_m = std::numeric_limits<int>::max();
        int best_g = 16, best_om = 1, best_s = 5;
        for (int cg = 16; cg <= 22; ++cg) {
            const uint64_t min_m = (static_cast<uint64_t>(nbits) + 34ull + cg - 1) / cg;
            const uint64_t max_d = (1ull << cg) - 1ull;
            const uint64_t sq_d = max_d * max_d;
            const int oms[3] = {1, 3, 5};
            for (int oi = 0; oi < 3; ++oi) {
                int om = oms[oi];
                int s = 5; // m >= 32
                while (static_cast<uint64_t>(om) * (1ull << s) < min_m) ++s;
                if (s > 20) continue;
                const uint64_t cm = static_cast<uint64_t>(om) * (1ull << s);
                if (cm >= (kP0P1 + sq_d - 1ull) / sq_d) continue;
                if (cm * sq_d >= kP0P1) continue;
                if (static_cast<int>(cm) < best_m ||
                    (static_cast<int>(cm) == best_m && om < best_om) ||
                    (static_cast<int>(cm) == best_m && om == best_om && cg < best_g)) {
                    best_m = static_cast<int>(cm); best_g = cg; best_om = om; best_s = s;
                }
            }
        }
        if (best_m == std::numeric_limits<int>::max())
            throw std::runtime_error("CRT coefficient range exceeded");
        g = best_g; m = best_m; len = 2 * m;
        nb_m = (m + kCarryBlockLimbs - 1) / kCarryBlockLimbs;
        nb_2m = (2 * m + kCarryBlockLimbs - 1) / kCarryBlockLimbs;

        try {
            ntt_half.init(best_om, best_s, allocs);
            ntt_full.init(best_om, best_s + 1, allocs);

            r0 = dmalloc<uint32_t>(len); r1 = dmalloc<uint32_t>(len);
            fi0 = dmalloc<uint32_t>(len); fi1 = dmalloc<uint32_t>(len);
            fn0 = dmalloc<uint32_t>(len); fn1 = dmalloc<uint32_t>(len);
            fr2_0 = dmalloc<uint32_t>(len); fr2_1 = dmalloc<uint32_t>(len);
            cmul0 = dmalloc<uint32_t>(len); cmul1 = dmalloc<uint32_t>(len);
            hn0 = dmalloc<uint32_t>(m); hn1 = dmalloc<uint32_t>(m);
            t_u32 = dmalloc<uint32_t>(2 * m);
            q_u32 = dmalloc<uint32_t>(m);
            d_a = dmalloc<uint32_t>(m); d_b = dmalloc<uint32_t>(m);
            d_n2 = dmalloc<uint32_t>(m); d_zero = dmalloc<uint32_t>(m);
            ck(cudaMemsetAsync(d_zero, 0, static_cast<size_t>(m) * 4, stream), "zero clr");
            d_one_m = dmalloc<uint32_t>(m); d_neg1_m = dmalloc<uint32_t>(m);
            d_sub_y = dmalloc<uint32_t>(m); d_sub_z = dmalloc<uint32_t>(m);
            u_maps = dmalloc<UCarryMap>(nb_2m);
            u_cin = dmalloc<uint64_t>(nb_2m);
            s_maps_y = dmalloc<SCarryMap>(nb_m); s_maps_z = dmalloc<SCarryMap>(nb_m);
            s_cin = dmalloc<int32_t>(nb_m);
            d_flag = dmalloc<uint32_t>(1);

            // Upload N and cache NTT_full(N) & NTT_half(N)
            put_raw(d_a, N);
            ntt_full.cache<1>(d_a, fn0, fn1, m, stream);
            ntt_half.cache<2>(d_a, hn0, hn1, m, stream);
            put_raw(d_n2, N * 2);

            // Compute N' = -N^-1 mod R (CPU for tiny m <= 128, GPU Newton lifting for large m!)
            const unsigned total_r_bits = static_cast<unsigned>(g) * static_cast<unsigned>(m);
            if (total_r_bits <= 2048) {
                Z mask = (Z(1) << total_r_bits) - 1;
                Z inv = 1;
                for (unsigned k = 1; k < total_r_bits;) {
                    unsigned next = std::min(total_r_bits, k * 2);
                    Z mk = (Z(1) << next) - 1;
                    inv = (inv * (2 - (N & mk) * inv)) & mk;
                    k = next;
                }
                Z negInv = (-inv) & mask;
                if (((N * negInv + 1) & mask) != 0)
                    throw std::runtime_error("Montgomery inverse validation failed");
                put_raw(d_b, negInv);
            } else {
                // Seed 16 limbs (~320 bits) on CPU (< 0.05 ms!), then lift to m limbs on GPU (~3 ms!)
                const unsigned seed_limbs = 16;
                const unsigned seed_bits = static_cast<unsigned>(g) * seed_limbs;
                Z smask = (Z(1) << seed_bits) - 1;
                Z inv = 1;
                for (unsigned k = 1; k < seed_bits;) {
                    unsigned next = std::min(seed_bits, k * 2);
                    Z mk = (Z(1) << next) - 1;
                    inv = (inv * (2 - (N & mk) * inv)) & mk;
                    k = next;
                }
                Z negInv0 = (-inv) & smask;
                put_raw(d_b, negInv0); // d_b holds current N' with N*d_b == -1 mod B^cur
                int cur = static_cast<int>(seed_limbs);
                while (cur < m) {
                    const int next = std::min(m, cur * 2);
                    // d_sub_y = (N * d_b + 2) mod R
                    full_mul_mod_R(d_b, fn0, fn1, d_sub_y, 2u);
                    // d_b = (d_b * d_sub_y) mod R
                    ntt_full.cache<1>(d_sub_y, cmul0, cmul1, m, stream);
                    full_mul_mod_R(d_b, cmul0, cmul1, d_b, 0u);
                    if (next < m) {
                        zero_tail_kernel<<<(m - next + 255) / 256, 256, 0, stream>>>(d_b, next, m);
                    }
                    cur = next;
                }
                // Verify (N * d_b + 1) mod R == 0 on GPU!
                full_mul_mod_R(d_b, fn0, fn1, d_sub_y, 1u);
                ck(cudaMemsetAsync(d_flag, 0, 4, stream), "inv chk clr");
                check_all_zero_kernel<<<(m + 255) / 256, 256, 0, stream>>>(d_sub_y, m, d_flag);
                uint32_t bad = 0;
                ck(cudaMemcpyAsync(&bad, d_flag, 4, cudaMemcpyDeviceToHost, stream), "inv chk rd");
                ck(cudaStreamSynchronize(stream), "inv chk sync");
                if (bad != 0u) throw std::runtime_error("GPU Montgomery inverse validation failed");
            }
            ntt_full.cache<1>(d_b, fi0, fi1, m, stream);

            // Compute rmod = R % N (tiny quotient < 2^34 -> < 1 ms on CPU!)
            Z rmod = (Z(1) << total_r_bits) % N;
            put_raw(d_one_m, rmod);
            put_raw(d_neg1_m, rmod == 0 ? Z(0) : (N - rmod));

            // Compute R^2 mod N on GPU via ~22 squarings of tilde_2 = (2 * R) mod N in Montgomery domain!
            Z tilde2 = (rmod << 1);
            if (tilde2 >= N) tilde2 -= N;
            // Compute tilde_2^(total_r_bits) in Montgomery domain = (2^(total_r_bits) * R) mod N = R^2 mod N!
            put_raw(d_b, tilde2);
            ntt_full.cache<1>(d_b, cmul0, cmul1, m, stream); // cache tilde_2
            ck(cudaMemcpyAsync(d_a, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "r2 init");
            int top = 31;
            while (top > 0 && ((total_r_bits >> top) & 1u) == 0) --top;
            for (int bit = top; bit >= 0; --bit) {
                mont(d_a, d_a, d_a, true);
                if ((total_r_bits >> bit) & 1u) mont(d_a, nullptr, d_a, false, 1u, cmul0, cmul1);
            }
            // d_a now holds R^2 mod N (in [0, 2*N)); cache it in fr2_0, fr2_1!
            ntt_full.cache<1>(d_a, fr2_0, fr2_1, m, stream);

            // Capture default square & mul graphs on (d_a, d_b)
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap sq");
            mont(d_a, d_a, d_a, true);
            ck(cudaStreamEndCapture(stream, &g_sq), "end sq");
            ck(cudaGraphInstantiate(&e_sq, g_sq, nullptr, nullptr, 0), "inst sq");

            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap mul");
            mont(d_a, d_b, d_a, false);
            ck(cudaStreamEndCapture(stream, &g_mul), "end mul");
            ck(cudaGraphInstantiate(&e_mul, g_mul, nullptr, nullptr, 0), "inst mul");
            ck(cudaStreamSynchronize(stream), "init sync");
        } catch (...) {
            release();
            throw;
        }
    }

    void release() noexcept {
        if (e_sq64) { cudaGraphExecDestroy(e_sq64); e_sq64 = nullptr; }
        if (g_sq64) { cudaGraphDestroy(g_sq64); g_sq64 = nullptr; }
        if (e_sq16) { cudaGraphExecDestroy(e_sq16); e_sq16 = nullptr; }
        if (g_sq16) { cudaGraphDestroy(g_sq16); g_sq16 = nullptr; }
        if (e_sq8) { cudaGraphExecDestroy(e_sq8); e_sq8 = nullptr; }
        if (g_sq8) { cudaGraphDestroy(g_sq8); g_sq8 = nullptr; }
        if (e_sq4) { cudaGraphExecDestroy(e_sq4); e_sq4 = nullptr; }
        if (g_sq4) { cudaGraphDestroy(g_sq4); g_sq4 = nullptr; }
        if (e_sq) { cudaGraphExecDestroy(e_sq); e_sq = nullptr; }
        if (g_sq) { cudaGraphDestroy(g_sq); g_sq = nullptr; }
        if (e_mul) { cudaGraphExecDestroy(e_mul); e_mul = nullptr; }
        if (g_mul) { cudaGraphDestroy(g_mul); g_mul = nullptr; }
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
    }
    ~Impl() { release(); }

    Z multiply(const Z& a, const Z& b) {
        encode(d_a, a);
        encode(d_b, b);
        ck(cudaGraphLaunch(e_mul, stream), "mul launch");
        return decode(d_a);
    }

    Z squares(const Z& a, unsigned count) {
        encode(d_a, a);
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaGraph_t g16 = nullptr; cudaGraphExec_t e16 = nullptr;
        try {
            if (count >= 16) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "sq16 cap");
                for (int i = 0; i < 16; ++i) mont(d_a, d_a, d_a, true);
                ck(cudaStreamEndCapture(stream, &g16), "sq16 end");
                ck(cudaGraphInstantiate(&e16, g16, nullptr, nullptr, 0), "sq16 inst");
            }
            ck(cudaStreamSynchronize(stream), "sq pre sync");
            ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
            ck(cudaEventRecord(ev0, stream), "rec0");
            unsigned rem = count;
            if (e16) {
                while (rem >= 16) { ck(cudaGraphLaunch(e16, stream), "sq16"); rem -= 16; }
            }
            while (rem-- > 0) ck(cudaGraphLaunch(e_sq, stream), "sq1");
            ck(cudaEventRecord(ev1, stream), "rec1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            squareMilliseconds = static_cast<double>(ms);
            cudaEventDestroy(ev1); cudaEventDestroy(ev0);
            if (e16) cudaGraphExecDestroy(e16);
            if (g16) cudaGraphDestroy(g16);
        } catch (...) {
            if (ev1) cudaEventDestroy(ev1);
            if (ev0) cudaEventDestroy(ev0);
            if (e16) cudaGraphExecDestroy(e16);
            if (g16) cudaGraphDestroy(g16);
            throw;
        }
        return decode(d_a);
    }

    Z power(const Z& a_in, const Z& e, Progress progress) {
        if (e < 0) throw std::runtime_error("negative modular exponent");
        Z a_mod = mod(a_in, modulus);
        if (e == 0) return Z(1) % modulus;
        if (a_mod == 0) return Z(0);
        if (a_mod == 1) return Z(1);
        const unsigned total = bits(e);

        // FAST PATH 1: Small base a < 2^30 -> ZERO extra NTTs for 1-bits (fused scalar scale_a + 4-bit pattern graphs!)
        if (a_mod < (Z(1) << 30)) {
            const uint32_t a32 = a_mod.convert_to<uint32_t>();
            ensure_sq_chain_graphs(total);
            ck(cudaMemcpyAsync(d_a, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "pow init 1");
            cudaGraph_t g_sqa = nullptr;
            cudaGraphExec_t e_sqa = nullptr;
            cudaGraph_t g_p4[16] = {};
            cudaGraphExec_t e_p4[16] = {};
            const bool use_p4 = (total >= 128);
            auto cleanup = [&]() {
                for (int p = 0; p < 16; ++p) {
                    if (e_p4[p]) cudaGraphExecDestroy(e_p4[p]);
                    if (g_p4[p]) cudaGraphDestroy(g_p4[p]);
                }
                if (e_sqa) cudaGraphExecDestroy(e_sqa); if (g_sqa) cudaGraphDestroy(g_sqa);
            };
            try {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap sqa");
                mont(d_a, d_a, d_a, true, a32);
                ck(cudaStreamEndCapture(stream, &g_sqa), "end sqa");
                ck(cudaGraphInstantiate(&e_sqa, g_sqa, nullptr, nullptr, 0), "inst sqa");

                if (use_p4) {
                    for (int pat = 1; pat < 16; ++pat) {
                        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap p4");
                        for (int b = 3; b >= 0; --b) {
                            mont(d_a, d_a, d_a, true, ((pat >> b) & 1) ? a32 : 1u);
                        }
                        ck(cudaStreamEndCapture(stream, &g_p4[pat]), "end p4");
                        ck(cudaGraphInstantiate(&e_p4[pat], g_p4[pat], nullptr, nullptr, 0), "inst p4");
                    }
                }
                unsigned done = 0;
                unsigned last_sync = 0;
                while (done < total) {
                    const unsigned bit = total - 1 - done;
                    if (!boost::multiprecision::bit_test(e, bit)) {
                        unsigned run = 1;
                        while (done + run < total && !boost::multiprecision::bit_test(e, total - 1 - (done + run))) ++run;
                        unsigned rem = run;
                        if (e_sq64) while (rem >= 64) { ck(cudaGraphLaunch(e_sq64, stream), "sq64"); rem -= 64; }
                        if (e_sq8)  while (rem >= 8)  { ck(cudaGraphLaunch(e_sq8, stream), "sq8");   rem -= 8; }
                        if (e_sq4)  while (rem >= 4)  { ck(cudaGraphLaunch(e_sq4, stream), "sq4");   rem -= 4; }
                        while (rem-- > 0) ck(cudaGraphLaunch(e_sq, stream), "sq1");
                        done += run;
                    } else if (use_p4 && done + 4 <= total) {
                        int pat = 0;
                        for (int b = 0; b < 4; ++b) {
                            pat = (pat << 1) | (boost::multiprecision::bit_test(e, total - 1 - (done + b)) ? 1 : 0);
                        }
                        ck(cudaGraphLaunch(e_p4[pat], stream), "launch p4");
                        done += 4;
                    } else {
                        ck(cudaGraphLaunch(e_sqa, stream), "launch sqa");
                        ++done;
                    }
                    if (done - last_sync >= 2048 || done == total) {
                        ck(cudaStreamSynchronize(stream), "pow sync");
                        last_sync = done;
                        if (progress) progress(done, total);
                    }
                }
                cleanup();
            } catch (...) { cleanup(); throw; }
            return decode(d_a);
        }

        // FAST PATH 1.5: Tiny exponent (< 32 bits) -> direct pre-captured e_sq/e_mul (zero alloc/graph overhead!)
        if (total < 32) {
            encode(d_b, a_mod);
            ck(cudaMemcpyAsync(d_a, d_b, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "pow tiny");
            for (int bit = static_cast<int>(total) - 2; bit >= 0; --bit) {
                ck(cudaGraphLaunch(e_sq, stream), "tiny sq");
                if (boost::multiprecision::bit_test(e, static_cast<unsigned>(bit))) {
                    ck(cudaGraphLaunch(e_mul, stream), "tiny mul");
                }
            }
            ck(cudaStreamSynchronize(stream), "tiny sync");
            if (progress) progress(total, total);
            return decode(d_a);
        }

        // FAST PATH 2: Large base -> 4/5-bit sliding window with DIF-cached odd powers!
        ensure_sq_chain_graphs(total);
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "meminfo win");
        int wbits = 1;
        if (total >= 64) {
            for (int cand : {6, 5, 4, 3, 2}) {
                const size_t entries = size_t(1) << (cand - 1);
                const size_t bytes = entries * static_cast<size_t>(len) * 8;
                if (bytes * 4 <= free_b && total >= entries * 12) { wbits = cand; break; }
            }
        }
        const size_t entries = size_t(1) << (wbits - 1);
        uint32_t *w0 = nullptr, *w1 = nullptr;
        std::vector<cudaGraph_t> mg(entries, nullptr);
        std::vector<cudaGraphExec_t> me(entries, nullptr);
        auto cleanup = [&]() {
            for (size_t i = 0; i < entries; ++i) {
                if (me[i]) cudaGraphExecDestroy(me[i]);
                if (mg[i]) cudaGraphDestroy(mg[i]);
            }
            if (w1) cudaFree(w1);
            if (w0) cudaFree(w0);
        };
        try {
            ck(cudaMalloc(&w0, entries * static_cast<size_t>(len) * 4), "win w0");
            ck(cudaMalloc(&w1, entries * static_cast<size_t>(len) * 4), "win w1");
            // Build table: w[0] = NTT(a^1), w[k] = NTT(a^(2k+1))
            encode(d_b, a_mod); // d_b = mont(a)
            ntt_full.cache<1>(d_b, w0, w1, m, stream);
            if (entries > 1) {
                // d_a = mont(a^2) -> cache in cmul0, cmul1
                mont(d_b, d_b, d_a, true);
                ntt_full.cache<1>(d_a, cmul0, cmul1, m, stream);
                // d_a = a^1, repeatedly multiply by a^2 -> a^3, a^5, ...
                ck(cudaMemcpyAsync(d_a, d_b, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "win seed");
                for (size_t k = 1; k < entries; ++k) {
                    mont(d_a, nullptr, d_a, false, 1u, cmul0, cmul1);
                    ntt_full.cache<1>(d_a, w0 + k * len, w1 + k * len, m, stream);
                }
            }
            for (size_t k = 0; k < entries; ++k) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap wm");
                mont(d_a, nullptr, d_a, false, 1u, w0 + k * len, w1 + k * len);
                ck(cudaStreamEndCapture(stream, &mg[k]), "end wm");
                ck(cudaGraphInstantiate(&me[k], mg[k], nullptr, nullptr, 0), "inst wm");
            }
            ck(cudaMemcpyAsync(d_a, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "win init 1");
            auto do_sqs = [&](unsigned cnt) {
                if (e_sq64) while (cnt >= 64) { ck(cudaGraphLaunch(e_sq64, stream), "sq64"); cnt -= 64; }
                if (e_sq16) while (cnt >= 16) { ck(cudaGraphLaunch(e_sq16, stream), "sq16"); cnt -= 16; }
                if (e_sq4)  while (cnt >= 4)  { ck(cudaGraphLaunch(e_sq4, stream), "sq4");   cnt -= 4; }
                while (cnt-- > 0) ck(cudaGraphLaunch(e_sq, stream), "sq1");
            };

            int bit = static_cast<int>(total) - 1;
            unsigned last_sync = 0;
            bool first_window = true;
            while (bit >= 0) {
                if (!boost::multiprecision::bit_test(e, static_cast<unsigned>(bit))) {
                    unsigned zrun = 1;
                    while (bit - static_cast<int>(zrun) >= 0 &&
                           !boost::multiprecision::bit_test(e, static_cast<unsigned>(bit - static_cast<int>(zrun)))) ++zrun;
                    if (!first_window) do_sqs(zrun);
                    bit -= static_cast<int>(zrun);
                } else {
                    int low = std::max(0, bit - wbits + 1);
                    while (low < bit && !boost::multiprecision::bit_test(e, static_cast<unsigned>(low))) ++low;
                    unsigned wlen = static_cast<unsigned>(bit - low + 1);
                    unsigned wval = 0;
                    for (int j = bit; j >= low; --j) {
                        wval = (wval << 1) | static_cast<unsigned>(boost::multiprecision::bit_test(e, static_cast<unsigned>(j)));
                    }
                    if (!first_window) do_sqs(wlen);
                    ck(cudaGraphLaunch(me[(wval - 1u) >> 1], stream), "launch wm");
                    first_window = false;
                    bit = low - 1;
                }
                const unsigned done = static_cast<unsigned>(static_cast<int>(total) - 1 - bit);
                if (done - last_sync >= 2048 || bit < 0) {
                    ck(cudaStreamSynchronize(stream), "win sync");
                    last_sync = done;
                    if (progress) progress(done, total);
                }
            }
            cleanup();
        } catch (...) { cleanup(); throw; }
        return decode(d_a);
    }

    // Pure-GPU (U,V,Q) double-and-add on persistent registers: ZERO mod_inverse_host, ZERO cudaMalloc!
    // Uses half-scaled constants hU0 = baseU/2, hV0 = baseV/2, hDU0 = D*baseU/2 mod N so every
    // Add step is just 4 mont() calls with no division by 2 and works even if gcd(D*baseU, N) > 1.
    LucasPairResult lucas_pair_uvq_gpu(const Z& baseU, const Z& baseV, const Z& baseQ,
                                       const Z& index, const Z& D, Progress progress) {
        ensure_lucas_scratch();
        const unsigned total = bits(index);
        const bool q_is_pos1 = (baseQ == 1);
        const bool q_is_neg1 = (baseQ == modulus - 1);
        const bool q_is_signed1 = q_is_pos1 || q_is_neg1;

        auto half_host = [&](const Z& x) -> Z {
            Z y = mod(x, modulus);
            if ((y & 1) != 0) y += modulus;
            return Z(y >> 1);
        };

        // Upload starting state (k = 1 -> U = baseU, V = baseV, Q = baseQ)
        encode(ld_u, baseU);
        encode(ld_v, baseV);
        if (!q_is_signed1) {
            encode(ld_qk, baseQ);
            ntt_full.cache<1>(ld_qk, ld_qb_c0, ld_qb_c1, m, stream);
        }

        // Check if any lower bit of index is 1 (if index is a power of 2, we never need Add!)
        bool need_add = false;
        for (int b = static_cast<int>(total) - 2; b >= 0; --b) {
            if (boost::multiprecision::bit_test(index, static_cast<unsigned>(b))) { need_add = true; break; }
        }
        if (need_add) {
            const Z hU0 = half_host(baseU);
            const Z hV0 = half_host(baseV);
            encode(ld_t0, hU0);
            ntt_full.cache<1>(ld_t0, ld_hu0_c0, ld_hu0_c1, m, stream);
            encode(ld_t1, hV0);
            ntt_full.cache<1>(ld_t1, ld_hv0_c0, ld_hv0_c1, m, stream);
            // Compute hDU0 = D * hU0 mod N on GPU (avoids huge host D*hU0 % N!)
            encode(ld_p, D);
            mont(ld_p, nullptr, ld_p, false, 1u, ld_hu0_c0, ld_hu0_c1);
            ntt_full.cache<1>(ld_p, ld_hdu0_c0, ld_hdu0_c1, m, stream);
        }

        auto do_double = [&](bool qk_neg) {
            // Share forward NTT of V between U' = U*V and V' = V^2 - 2*Qk!
            ntt_full.cache<1>(ld_v, cmul0, cmul1, m, stream);
            mont(ld_u, nullptr, ld_u, false, 1u, cmul0, cmul1); // U' = U * V
            mont(ld_v, nullptr, ld_t0, false, 1u, cmul0, cmul1); // t0 = V^2
            if (q_is_signed1) {
                sub_mod_2n(ld_t0, qk_neg ? ld_2neg : ld_2pos, ld_v);
            } else {
                add_mod_2n(ld_qk, ld_qk, ld_2qk);
                sub_mod_2n(ld_t0, ld_2qk, ld_v);
                mont(ld_qk, ld_qk, ld_qk, true); // Q' = Q^2
            }
        };

        auto do_add = [&]() {
            // U'' = U*hV0 + V*hU0, V'' = V*hV0 + U*hDU0
            mont(ld_u, nullptr, ld_t0, false, 1u, ld_hv0_c0, ld_hv0_c1);
            mont(ld_v, nullptr, ld_t1, false, 1u, ld_hu0_c0, ld_hu0_c1);
            add_mod_2n(ld_t0, ld_t1, ld_pq); // ld_pq holds new U''
            mont(ld_v, nullptr, ld_t0, false, 1u, ld_hv0_c0, ld_hv0_c1);
            mont(ld_u, nullptr, ld_t1, false, 1u, ld_hdu0_c0, ld_hdu0_c1);
            add_mod_2n(ld_t0, ld_t1, ld_v);  // V''
            ck(cudaMemcpyAsync(ld_u, ld_pq, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "uvq u");
            if (!q_is_signed1) {
                mont(ld_qk, nullptr, ld_qk, false, 1u, ld_qb_c0, ld_qb_c1);
            }
        };

        // For longer exponents (>= 256 bits), capture 2-3 tiny graphs to eliminate host launch latency
        cudaGraph_t ug[4] = {}; cudaGraphExec_t ue[4] = {};
        auto uclean = [&]() {
            for (int i = 0; i < 4; ++i) {
                if (ue[i]) cudaGraphExecDestroy(ue[i]);
                if (ug[i]) cudaGraphDestroy(ug[i]);
            }
        };
        try {
            const bool use_graphs = (total >= 256);
            if (use_graphs) {
                if (q_is_signed1) {
                    const int ngraphs = q_is_neg1 ? 4 : 2;
                    for (int gi = 0; gi < ngraphs; ++gi) {
                        const bool bit1 = (gi & 1) != 0;
                        const bool qk_neg = (gi & 2) != 0;
                        if (bit1 && !need_add) continue;
                        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap uvq");
                        do_double(qk_neg);
                        if (bit1) do_add();
                        ck(cudaStreamEndCapture(stream, &ug[gi]), "end uvq");
                        ck(cudaGraphInstantiate(&ue[gi], ug[gi], nullptr, nullptr, 0), "inst uvq");
                    }
                } else {
                    for (int gi = 0; gi < 2; ++gi) {
                        if (gi == 1 && !need_add) continue;
                        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap uvqg");
                        do_double(false);
                        if (gi == 1) do_add();
                        ck(cudaStreamEndCapture(stream, &ug[gi]), "end uvqg");
                        ck(cudaGraphInstantiate(&ue[gi], ug[gi], nullptr, nullptr, 0), "inst uvqg");
                    }
                }
            }

            bool k_odd = true; // started at k = 1 (MSB = 1)
            for (unsigned done = 1; done < total; ++done) {
                const bool bit1 = boost::multiprecision::bit_test(index, total - 1 - done);
                const bool qk_neg = q_is_neg1 && k_odd;
                if (use_graphs) {
                    const int gi = q_is_signed1 ? ((qk_neg ? 2 : 0) | (bit1 ? 1 : 0)) : (bit1 ? 1 : 0);
                    ck(cudaGraphLaunch(ue[gi], stream), "launch uvq");
                } else {
                    do_double(qk_neg);
                    if (bit1) do_add();
                }
                k_odd = bit1;
                if ((done + 1) % 256 == 0 || done + 1 == total) {
                    ck(cudaStreamSynchronize(stream), "uvq sync");
                    if (progress) progress(done + 1, total);
                }
            }
            if (total == 1 && progress) progress(1, 1);
            Z U_res = decode(ld_u);
            Z V_res = decode(ld_v);
            Z Q_res = q_is_pos1 ? (Z(1) % modulus)
                    : q_is_neg1 ? (k_odd ? (modulus - 1) : Z(1))
                    : decode(ld_qk);
            uclean();
            return {U_res, V_res, Q_res};
        } catch (...) { uclean(); throw; }
    }

    // Montgomery Ladder for LucasPairResult (2 mont()/bit for Q=+-1, 3 mont()/bit for small Q)!
    LucasPairResult lucas_pair_power(const Z& baseU_in, const Z& baseV_in, const Z& baseQ_in,
                                     const Z& index, const Z& D_in, Progress progress) {
        if (index < 0) throw std::runtime_error("negative Lucas exponent");
        const Z baseU = mod(baseU_in, modulus);
        const Z baseV = mod(baseV_in, modulus);
        const Z baseQ = mod(baseQ_in, modulus);
        const Z D = mod(D_in, modulus);
        if (index == 0) return {Z(0), Z(2) % modulus, Z(1) % modulus};
        if (index == 1) return {baseU, baseV, baseQ};

        const unsigned total = bits(index);
        // CRITICAL: Never run O(B^2) host mod_inverse on a huge baseU (e.g. 552 Morrison tree branches!).
        // Use the 2-mont/bit Montgomery ladder only when baseU==0 or (long exponent AND tiny D*baseU <= 64 bits,
        // such as Morrison root where baseU==1 and D is a small int -> <0.1 ms inverse).
        // For all Morrison branches (large baseU) or short exponents, run pure-GPU (U,V,Q) with zero mod_inverse!
        const bool tiny_du = (baseU != 0 && bits(baseU) <= 32 && bits(D) <= 32);
        if (baseU != 0 && (!tiny_du || total < 256)) {
            return lucas_pair_uvq_gpu(baseU, baseV, baseQ, index, D, progress);
        }

        // Fast O(1)-division host inverse for tiny D * baseU (<= 64 bits)
        bool inv_ok = false;
        Z inv_du = 0;
        if (baseU != 0) {
            inv_du = mod_inverse_host(mod(D * baseU, modulus), modulus, inv_ok);
            if (!inv_ok) {
                return lucas_pair_uvq_gpu(baseU, baseV, baseQ, index, D, progress);
            }
        }

        const bool q_is_pos1 = (baseQ == 1);
        const bool q_is_neg1 = (baseQ == modulus - 1);
        const bool q_is_signed1 = q_is_pos1 || q_is_neg1;
        const bool q_is_small_pos = (!q_is_signed1 && baseQ > 0 && baseQ < (Z(1) << 30));
        const bool q_is_small_neg = (!q_is_signed1 && !q_is_small_pos && baseQ > 0 && (modulus - baseQ) < (Z(1) << 30));
        const bool p_is_pos1 = (baseV == 1);

        ensure_lucas_scratch();
        uint32_t *d_v0 = ld_v0, *d_v1 = ld_v1, *d_qk = ld_qk;
        uint32_t *d_p = ld_p, *d_pneg = ld_pneg, *d_t0 = ld_t0, *d_t1 = ld_t1;
        uint32_t *d_2pos = ld_2pos, *d_2neg = ld_2neg;
        uint32_t *d_pq = ld_pq, *d_2qk = ld_2qk;
        uint32_t *d_qbase_c0 = ld_qb_c0, *d_qbase_c1 = ld_qb_c1;
        uint32_t *d_p_c0 = ld_hv0_c0, *d_p_c1 = ld_hv0_c1;
        cudaGraph_t lg[4] = {}; cudaGraphExec_t le[4] = {};
        auto cleanup = [&]() {
            for (int i = 0; i < 4; ++i) {
                if (le[i]) cudaGraphExecDestroy(le[i]);
                if (lg[i]) cudaGraphDestroy(lg[i]);
            }
        };
        try {
            encode(d_v0, Z(2) % modulus);
            encode(d_v1, baseV);
            encode(d_p, baseV);
            encode(d_pneg, baseV == 0 ? Z(0) : (modulus - baseV));
            ck(cudaMemcpyAsync(d_qk, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "lqk");

            if (!q_is_signed1) {
                if (!p_is_pos1) {
                    ntt_full.cache<1>(d_p, d_p_c0, d_p_c1, m, stream);
                }
                encode(d_t0, baseQ);
                ntt_full.cache<1>(d_t0, d_qbase_c0, d_qbase_c1, m, stream);
            }

            // Capture ladder step graphs!
            // If q_is_signed1: 4 graphs indexed by (qk_is_neg << 1) | bit
            // Else: 2 graphs indexed by bit (0 or 1)
            auto build_signed1_step = [&](bool bit1, bool qk_neg) {
                const uint32_t* p_term = qk_neg ? d_pneg : d_p;
                const uint32_t* two_q = qk_neg ? d_2neg : d_2pos;
                // Share forward NTT of V0 (when !bit1) or V1 (when bit1)!
                if (!bit1) {
                    ntt_full.cache<1>(d_v0, cmul0, cmul1, m, stream);
                    mont(d_v1, nullptr, d_t1, false, 1u, cmul0, cmul1); // d_t1 = V0*V1
                    sub_mod_2n(d_t1, p_term, d_v1);                     // V1 = V0*V1 - P*Qk
                    mont(d_v0, nullptr, d_t0, true, 1u, cmul0, cmul1); // d_t0 = V0^2 (ZERO-DIF reuse of cached V0!)
                    sub_mod_2n(d_t0, two_q, d_v0);                      // V0 = V0^2 - 2*Qk
                } else {
                    const uint32_t* two_q_next = (qk_neg ^ q_is_neg1) ? d_2neg : d_2pos;
                    ntt_full.cache<1>(d_v1, cmul0, cmul1, m, stream);
                    mont(d_v0, nullptr, d_t0, false, 1u, cmul0, cmul1); // d_t0 = V0*V1
                    sub_mod_2n(d_t0, p_term, d_v0);                     // V0 = V0*V1 - P*Qk
                    mont(d_v1, nullptr, d_t1, true, 1u, cmul0, cmul1); // d_t1 = V1^2 (ZERO-DIF reuse of cached V1!)
                    sub_mod_2n(d_t1, two_q_next, d_v1);                 // V1 = V1^2 - 2*Qk*Q
                }
            };

            auto build_general_step = [&](bool bit1) {
                // pq_ptr = P * Qk (if P == 1, reuse d_qk directly with ZERO mont()!)
                const uint32_t* pq_ptr = d_qk;
                if (!p_is_pos1) {
                    mont(d_qk, nullptr, d_pq, false, 1u, d_p_c0, d_p_c1);
                    pq_ptr = d_pq;
                }
                if (!bit1) {
                    // d_2qk = 2 * Qk
                    add_mod_2n(d_qk, d_qk, d_2qk);
                    ntt_full.cache<1>(d_v0, cmul0, cmul1, m, stream);
                    mont(d_v1, nullptr, d_t1, false, 1u, cmul0, cmul1);
                    sub_mod_2n(d_t1, pq_ptr, d_v1);
                    mont(d_v0, nullptr, d_t0, true, 1u, cmul0, cmul1);
                    sub_mod_2n(d_t0, d_2qk, d_v0);
                    mont(d_qk, d_qk, d_qk, true, 1u); // Qk = Qk^2
                } else {
                    // d_2qk = 2 * Qk * Q_ (using cached d_qbase_c0/c1!)
                    mont(d_qk, nullptr, d_2qk, false, 1u, d_qbase_c0, d_qbase_c1);
                    add_mod_2n(d_2qk, d_2qk, d_2qk);
                    ntt_full.cache<1>(d_v1, cmul0, cmul1, m, stream);
                    mont(d_v0, nullptr, d_t0, false, 1u, cmul0, cmul1);
                    sub_mod_2n(d_t0, pq_ptr, d_v0);
                    mont(d_v1, nullptr, d_t1, true, 1u, cmul0, cmul1);
                    sub_mod_2n(d_t1, d_2qk, d_v1);
                    if (q_is_small_pos) {
                        mont(d_qk, d_qk, d_qk, true, baseQ.convert_to<uint32_t>());
                    } else if (q_is_small_neg) {
                        mont(d_qk, d_qk, d_t0, true, (modulus - baseQ).convert_to<uint32_t>());
                        sub_mod_2n(d_zero, d_t0, d_qk);
                    } else {
                        mont(d_qk, d_qk, d_qk, true, 1u);
                        mont(d_qk, nullptr, d_qk, false, 1u, d_qbase_c0, d_qbase_c1);
                    }
                }
            };

            if (q_is_signed1) {
                for (int gi = 0; gi < 4; ++gi) {
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap ls");
                    build_signed1_step((gi & 1) != 0, (gi & 2) != 0);
                    ck(cudaStreamEndCapture(stream, &lg[gi]), "end ls");
                    ck(cudaGraphInstantiate(&le[gi], lg[gi], nullptr, nullptr, 0), "inst ls");
                }
            } else {
                for (int gi = 0; gi < 2; ++gi) {
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap lg");
                    build_general_step(gi != 0);
                    ck(cudaStreamEndCapture(stream, &lg[gi]), "end lg");
                    ck(cudaGraphInstantiate(&le[gi], lg[gi], nullptr, nullptr, 0), "inst lg");
                }
            }

            bool k_odd = false;
            for (unsigned done = 0; done < total; ++done) {
                const bool bit1 = boost::multiprecision::bit_test(index, total - 1 - done);
                if (q_is_signed1) {
                    const bool qk_neg = q_is_neg1 && k_odd;
                    const int gi = (qk_neg ? 2 : 0) | (bit1 ? 1 : 0);
                    ck(cudaGraphLaunch(le[gi], stream), "launch ls");
                    k_odd = bit1;
                } else {
                    ck(cudaGraphLaunch(le[bit1 ? 1 : 0], stream), "launch lg");
                }
                if ((done + 1) % 256 == 0 || done + 1 == total) {
                    ck(cudaStreamSynchronize(stream), "lucas sync");
                    if (progress) progress(done + 1, total);
                }
            }
            Z V0 = decode(d_v0);
            Z V1 = decode(d_v1);
            Z Q_res = q_is_pos1 ? (Z(1) % modulus)
                    : q_is_neg1 ? (k_odd ? (modulus - 1) : Z(1))
                    : decode(d_qk);
            Z U_res = 0;
            if (baseU != 0) {
                // U = (2*V1 - baseV*V0) * inv(D*baseU) mod N (computed on GPU for huge N!)
                Z pv0 = multiply(baseV, V0);
                Z num = mod(2 * V1 - pv0, modulus);
                U_res = multiply(num, inv_du);
            }
            cleanup();
            return {U_res, V0, Q_res};
        } catch (...) { cleanup(); throw; }
    }
};

CudaMod::CudaMod(const Z& n, int device) : p(new Impl(n, device)) {}
CudaMod::~CudaMod() = default;
unsigned CudaMod::length() const { return static_cast<unsigned>(p->len); }
Z CudaMod::multiply(const Z& a, const Z& b) { return p->multiply(a, b); }
Z CudaMod::power(const Z& a, const Z& e, Progress progress) { return p->power(a, e, progress); }
LucasPairResult CudaMod::lucas_pair_power(const Z& baseU, const Z& baseV, const Z& baseQ,
                                          const Z& index, const Z& D, Progress progress) {
    return p->lucas_pair_power(baseU, baseV, baseQ, index, D, progress);
}
Z CudaMod::squares(const Z& a, unsigned count) { return p->squares(a, count); }
double CudaMod::last_square_milliseconds() const { return p->squareMilliseconds; }
std::string device_name(int device) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "device_name");
    return prop.name;
}

} // namespace cpprove

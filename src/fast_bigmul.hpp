// SPDX-License-Identifier: MIT
// Fast O(n log n) CPU big-integer arithmetic for boost::multiprecision::cpp_int:
// - When CPPPROVER_USE_GMP is defined (Linux static libgmp.a): GMP FFT/Burnikel-Ziegler/HGCD.
// - Otherwise (Windows zero-DLL standalone build): 2-tier 2-thread zero-divq Shoup+Mont NTT:
//     * Tier 1 (product <= 79.5M bits / 23.9M digits): 19-bit 2-prime NTT (943718401, 998244353), L <= 2^22
//     * Tier 2 (product <= 268.4M bits / 80.8M digits): 16-bit 2-prime NTT (469762049, 754974721), L <= 2^24
//   plus O(n log n) Newton reciprocal for pow2_mod and divmod, plus zero-copy limb-scan mod_u64 & jacobi_i64.
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>
#ifdef CPPPROVER_USE_GMP
#include <gmp.h>
#endif

namespace fast_bigmul {
using boost::multiprecision::cpp_int;

inline unsigned bit_len(const cpp_int& x) {
    return x == 0 ? 0u : static_cast<unsigned>(boost::multiprecision::msb(x < 0 ? cpp_int(-x) : x)) + 1u;
}

// Fast zero-copy n % m for non-negative n and 1 <= m < 2^32 (or any m > 0 via 128-bit / limb scan)
inline uint64_t mod_u64_abs(const cpp_int& n, uint64_t m) {
    if (m <= 1ull || n == 0) return 0ull;
    const auto& be = n.backend();
    const size_t sz = be.size();
    const auto* limbs = be.limbs();
    using limb_t = std::remove_cv_t<std::remove_reference_t<decltype(limbs[0])>>;
    constexpr unsigned LBITS = sizeof(limb_t) * 8u;
    if constexpr (LBITS == 64u) {
#if defined(__SIZEOF_INT128__)
        unsigned __int128 rem = 0;
        for (size_t i = sz; i-- > 0;) {
            rem = ((rem << 64) | static_cast<unsigned __int128>(limbs[i])) % m;
        }
        return static_cast<uint64_t>(rem);
#else
        if (m <= 0xFFFFFFFFull) {
            uint64_t rem = 0;
            for (size_t i = sz; i-- > 0;) {
                const uint64_t w = static_cast<uint64_t>(limbs[i]);
                rem = ((rem << 32) | (w >> 32)) % m;
                rem = ((rem << 32) | (w & 0xFFFFFFFFull)) % m;
            }
            return rem;
        }
        cpp_int r = (n < 0 ? cpp_int(-n) : n) % m;
        return r.convert_to<uint64_t>();
#endif
    } else {
        // 32-bit limbs (e.g., Windows MSVC cpp_int uses uint32_t limbs!)
        if (m <= 0xFFFFFFFFull) {
            uint64_t rem = 0;
            for (size_t i = sz; i-- > 0;) {
                rem = ((rem << 32) | static_cast<uint64_t>(limbs[i])) % m;
            }
            return rem;
        }
        cpp_int r = (n < 0 ? cpp_int(-n) : n) % m;
        return r.convert_to<uint64_t>();
    }
}

// Fast zero-copy Jacobi symbol (a / n) for small signed 64-bit a and odd positive cpp_int n >= 3.
// Zero heap allocations and zero big-int copies!
inline int jacobi_i64(int64_t a, const cpp_int& n) {
    if (a == 0) return 0;
    const uint32_t n_low8 = static_cast<uint32_t>(n.backend().limbs()[0]) & 7u;
    int s = 1;
    uint64_t ua;
    if (a < 0) {
        if ((n_low8 & 3u) == 3u) s = -s;
        ua = static_cast<uint64_t>(-(a + 1)) + 1ull;
    } else {
        ua = static_cast<uint64_t>(a);
    }
    unsigned tz = 0;
    while ((ua & 1ull) == 0ull) { ua >>= 1; ++tz; }
    if ((tz & 1u) != 0u && (n_low8 == 3u || n_low8 == 5u)) s = -s;
    if (ua == 1ull) return s;
    // Quadratic reciprocity: (ua / n) = (-1)^(((ua-1)/2)*((n-1)/2)) * (n mod ua / ua)
    if ((ua & 3ull) == 3ull && (n_low8 & 3u) == 3u) s = -s;
    uint64_t r = mod_u64_abs(n, ua);
    uint64_t m = ua;
    while (r != 0ull) {
        while ((r & 1ull) == 0ull) {
            r >>= 1;
            const uint64_t m8 = m & 7ull;
            if (m8 == 3ull || m8 == 5ull) s = -s;
        }
        std::swap(r, m);
        if ((r & 3ull) == 3ull && (m & 3ull) == 3ull) s = -s;
        r %= m;
    }
    return (m == 1ull) ? s : 0;
}

inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ull) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

#ifdef CPPPROVER_USE_GMP
inline void cpp_int_to_mpz(const cpp_int& x, mpz_t out) {
    if (x == 0) { mpz_set_ui(out, 0); return; }
    const bool neg = (x < 0);
    const auto& be = x.backend();
    const size_t sz = be.size();
    const auto* limbs = be.limbs();
    using limb_t = std::remove_cv_t<std::remove_reference_t<decltype(limbs[0])>>;
    mpz_import(out, sz, -1, sizeof(limb_t), 0, 0, limbs);
    if (neg) mpz_neg(out, out);
}

inline cpp_int mpz_to_cpp_int(const mpz_t x) {
    const int sgn = mpz_sgn(x);
    if (sgn == 0) return 0;
    size_t count = 0;
    const size_t nwords = (mpz_sizeinbase(x, 2) + 63) / 64;
    std::vector<uint64_t> words(nwords + 1, 0);
    mpz_export(words.data(), &count, -1, sizeof(uint64_t), 0, 0, x);
    cpp_int r = 0;
    if (count > 0) import_bits(r, words.begin(), words.begin() + static_cast<std::ptrdiff_t>(count), 64, false);
    return (sgn < 0) ? cpp_int(-r) : r;
}

inline cpp_int mul_or_sqr(const cpp_int& a, const cpp_int& b, bool is_sqr) {
    if (a == 0 || (!is_sqr && b == 0)) return 0;
    const bool sq = is_sqr || (&a == &b);
    const bool neg_a = (a < 0);
    const bool neg_b = sq ? neg_a : (b < 0);
    if (a.backend().size() < 64u || (!sq && b.backend().size() < 64u)) {
        return sq ? cpp_int(a * a) : cpp_int(a * b);
    }
    mpz_t ma, mr;
    mpz_init(ma); mpz_init(mr);
    cpp_int_to_mpz(a, ma);
    if (sq) {
        mpz_mul(mr, ma, ma);
    } else {
        mpz_t mb;
        mpz_init(mb);
        cpp_int_to_mpz(b, mb);
        mpz_mul(mr, ma, mb);
        mpz_clear(mb);
    }
    cpp_int r = mpz_to_cpp_int(mr);
    mpz_clear(ma); mpz_clear(mr);
    (void)neg_a; (void)neg_b;
    return r;
}

inline cpp_int pow2_mod(uint64_t exp_bits, const cpp_int& mod) {
    const uint64_t nbits = static_cast<uint64_t>(boost::multiprecision::msb(mod)) + 1ull;
    if (exp_bits < nbits) return cpp_int(1) << static_cast<unsigned>(exp_bits);
    mpz_t m, r;
    mpz_init(m); mpz_init(r);
    cpp_int_to_mpz(mod, m);
    mpz_set_ui(r, 0);
    mpz_setbit(r, static_cast<mp_bitcnt_t>(exp_bits));
    mpz_fdiv_r(r, r, m);
    cpp_int out = mpz_to_cpp_int(r);
    mpz_clear(m); mpz_clear(r);
    return out;
}

inline void divmod(const cpp_int& a, const cpp_int& b, cpp_int& q, cpp_int& r) {
    if (b == 0) throw std::runtime_error("division by zero");
    if (a >= 0 && b > 0 && a < b) { q = 0; r = a; return; }
    if (a.backend().size() < 64u && b.backend().size() < 64u) {
        boost::multiprecision::divide_qr(a, b, q, r);
        return;
    }
    mpz_t za, zb, zq, zr;
    mpz_init(za); mpz_init(zb); mpz_init(zq); mpz_init(zr);
    cpp_int_to_mpz(a, za);
    cpp_int_to_mpz(b, zb);
    mpz_tdiv_qr(zq, zr, za, zb);
    q = mpz_to_cpp_int(zq);
    r = mpz_to_cpp_int(zr);
    mpz_clear(za); mpz_clear(zb); mpz_clear(zq); mpz_clear(zr);
}

inline cpp_int fast_gcd(const cpp_int& a, const cpp_int& b) {
    if (a == 0) return b < 0 ? cpp_int(-b) : b;
    if (b == 0) return a < 0 ? cpp_int(-a) : a;
    if (a.backend().size() < 32u && b.backend().size() < 32u) {
        cpp_int aa = a < 0 ? cpp_int(-a) : a;
        cpp_int bb = b < 0 ? cpp_int(-b) : b;
        return boost::multiprecision::gcd(aa, bb);
    }
    mpz_t za, zb, zg;
    mpz_init(za); mpz_init(zb); mpz_init(zg);
    cpp_int_to_mpz(a, za);
    cpp_int_to_mpz(b, zb);
    mpz_gcd(zg, za, zb);
    cpp_int r = mpz_to_cpp_int(zg);
    mpz_clear(za); mpz_clear(zb); mpz_clear(zg);
    return r;
}

#else
namespace detail {
inline uint32_t pm_u32(uint32_t x, uint64_t e, uint32_t p) {
    uint64_t r = 1, v = x % p;
    while (e) { if (e & 1ull) r = (r * v) % p; v = (v * v) % p; e >>= 1; }
    return static_cast<uint32_t>(r);
}
inline uint32_t shoup_cpu(uint32_t x, uint32_t w, uint32_t ws, uint32_t p) {
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * ws) >> 32);
    return x * w - q * p; // strictly in [0, 2*p) for x < 4*p
}
inline uint32_t mont_mul_cpu(uint32_t x, uint32_t y, uint32_t p, uint32_t nprime) {
    const uint64_t t = static_cast<uint64_t>(x) * y;
    const uint32_t m = static_cast<uint32_t>(t) * nprime;
    const uint32_t u = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * p) >> 32);
    return (u >= p) ? (u - p) : u;
}

template <int LimbBits, uint32_t P0, uint32_t G0, uint32_t NP0, uint32_t P1, uint32_t G1, uint32_t NP1, uint32_t INV_P0_P1>
inline cpp_int ntt_mul_2prime(const cpp_int& pa, const cpp_int& pb, bool sq) {
    std::vector<uint32_t> la, lb;
    la.reserve((boost::multiprecision::msb(pa) + LimbBits) / LimbBits + 1u);
    export_bits(pa, std::back_inserter(la), LimbBits, false);
    if (!sq) {
        lb.reserve((boost::multiprecision::msb(pb) + LimbBits) / LimbBits + 1u);
        export_bits(pb, std::back_inserter(lb), LimbBits, false);
    }
    const size_t na = la.size();
    const size_t nb = sq ? na : lb.size();
    size_t L = 1;
    while (L < na + nb) L <<= 1;

    constexpr uint32_t INV_P0_P1_S = static_cast<uint32_t>((static_cast<uint64_t>(INV_P0_P1) << 32) / P1);
    constexpr uint32_t R2_0 = static_cast<uint32_t>(((static_cast<uint64_t>(1ull << 32) % P0) * ((1ull << 32) % P0)) % P0);
    constexpr uint32_t R2_1 = static_cast<uint32_t>(((static_cast<uint64_t>(1ull << 32) % P1) * ((1ull << 32) % P1)) % P1);

    auto ntt = [](std::vector<uint32_t>& v, bool inv, uint32_t p, uint32_t g) {
        const size_t n = v.size();
        const uint32_t p2 = 2u * p;
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(v[i], v[j]);
        }
        std::vector<uint32_t> ws, wss;
        ws.reserve(n >> 1);
        wss.reserve(n >> 1);
        for (size_t len = 2; len <= n; len <<= 1) {
            uint32_t wl = pm_u32(g, (p - 1ull) / len, p);
            if (inv) wl = pm_u32(wl, p - 2ull, p);
            const size_t half = len >> 1;
            ws.resize(half);
            wss.resize(half);
            uint64_t cur = 1;
            for (size_t j = 0; j < half; ++j) {
                const uint32_t w = static_cast<uint32_t>(cur);
                ws[j] = w;
                wss[j] = static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
                cur = (cur * wl) % p;
            }
            for (size_t i = 0; i < n; i += len) {
                uint32_t* vp0 = v.data() + i;
                uint32_t* vp1 = vp0 + half;
                for (size_t j = 0; j < half; ++j) {
                    uint32_t u = vp0[j];
                    if (u >= p2) u -= p2;
                    const uint32_t w = shoup_cpu(vp1[j], ws[j], wss[j], p);
                    vp0[j] = u + w;
                    vp1[j] = u + p2 - w;
                }
            }
        }
        for (auto& x : v) {
            if (x >= p2) x -= p2;
            if (x >= p) x -= p;
        }
    };

    std::vector<uint32_t> a0(L, 0), a1(L, 0);
    for (size_t i = 0; i < na; ++i) a0[i] = a1[i] = la[i];

    auto run_plane = [&](std::vector<uint32_t>& ap, uint32_t P, uint32_t G, uint32_t NP, uint32_t R2) {
        ntt(ap, false, P, G);
        const uint32_t invL = pm_u32(static_cast<uint32_t>(L), P - 2ull, P);
        const uint32_t invL_R2 = static_cast<uint32_t>((static_cast<uint64_t>(invL) * R2) % P);
        if (sq) {
            for (size_t i = 0; i < L; ++i) {
                const uint32_t v = mont_mul_cpu(ap[i], invL_R2, P, NP);
                ap[i] = mont_mul_cpu(v, ap[i], P, NP);
            }
        } else {
            std::vector<uint32_t> bp(L, 0);
            for (size_t i = 0; i < nb; ++i) bp[i] = lb[i];
            ntt(bp, false, P, G);
            for (size_t i = 0; i < L; ++i) {
                const uint32_t v = mont_mul_cpu(ap[i], invL_R2, P, NP);
                ap[i] = mont_mul_cpu(v, bp[i], P, NP);
            }
        }
        ntt(ap, true, P, G);
    };

    if (L >= 65536u) {
        std::thread t1([&]() { run_plane(a1, P1, G1, NP1, R2_1); });
        run_plane(a0, P0, G0, NP0, R2_0);
        t1.join();
    } else {
        run_plane(a0, P0, G0, NP0, R2_0);
        run_plane(a1, P1, G1, NP1, R2_1);
    }

    const size_t out_n = na + nb;
    std::vector<uint32_t> out(out_n + 6, 0);
    uint64_t carry = 0;
    constexpr uint32_t MASK = (1u << LimbBits) - 1u;
    for (size_t i = 0; i < out_n; ++i) {
        const uint32_t x0 = a0[i], x1 = a1[i];
        const uint32_t diff = (x1 >= x0) ? (x1 - x0) : (x1 + P1 - x0);
        uint32_t t = shoup_cpu(diff, INV_P0_P1, INV_P0_P1_S, P1);
        if (t >= P1) t -= P1;
        const uint64_t c = static_cast<uint64_t>(x0) + static_cast<uint64_t>(P0) * t;
        const uint64_t lo = (c & MASK) + (carry & MASK);
        out[i] = static_cast<uint32_t>(lo & MASK);
        carry = (c >> LimbBits) + (carry >> LimbBits) + (lo >> LimbBits);
    }
    size_t pos = out_n;
    while (carry) { out[pos++] = static_cast<uint32_t>(carry & MASK); carry >>= LimbBits; }
    while (pos > 1 && out[pos - 1] == 0) --pos;
    cpp_int r = 0;
    import_bits(r, out.begin(), out.begin() + static_cast<std::ptrdiff_t>(pos), LimbBits, false);
    return r;
}
} // namespace detail

inline cpp_int mul_or_sqr(const cpp_int& a, const cpp_int& b, bool is_sqr) {
    if (a == 0 || (!is_sqr && b == 0)) return 0;
    const bool neg_a = (a < 0);
    const bool sq = is_sqr || (&a == &b);
    const bool neg_b = sq ? neg_a : (b < 0);
    cpp_int tmp_a, tmp_b;
    const cpp_int* pa = &a;
    if (neg_a) { tmp_a = -a; pa = &tmp_a; }
    const cpp_int* pb = sq ? pa : &b;
    if (!sq && neg_b) { tmp_b = -b; pb = &tmp_b; }

    const uint64_t ba = static_cast<uint64_t>(boost::multiprecision::msb(*pa)) + 1ull;
    const uint64_t bb = sq ? ba : (static_cast<uint64_t>(boost::multiprecision::msb(*pb)) + 1ull);
    if (ba < 4096ull || bb < 4096ull) {
        cpp_int r = sq ? cpp_int((*pa) * (*pa)) : cpp_int((*pa) * (*pb));
        return (neg_a ^ neg_b) ? cpp_int(-r) : r;
    }

    const uint64_t na19 = (ba + 18ull) / 19ull;
    const uint64_t nb19 = (bb + 18ull) / 19ull;
    cpp_int r;
    if (na19 + nb19 <= (1ull << 22) && std::min(na19, nb19) <= 3400000ull) {
        // Tier 1: 19-bit (P0 = 943718401 = 225*2^22+1, P1 = 998244353 = 119*2^23+1, inv = 844668317)
        // Exact up to 79.5M product bits (~23.9M decimal digits)!
        r = detail::ntt_mul_2prime<19, 943718401u, 7u, 943718399u, 998244353u, 3u, 998244351u, 844668317u>(*pa, *pb, sq);
    } else {
        const uint64_t na16 = (ba + 15ull) / 16ull;
        const uint64_t nb16 = (bb + 15ull) / 16ull;
        if (na16 + nb16 <= (1ull << 24)) {
            // Tier 2: 16-bit (P0 = 469762049 = 7*2^26+1, P1 = 754974721 = 45*2^24+1, inv = 399692502)
            // Exact up to 268.4M product bits (~80.8M decimal digits)!
            r = detail::ntt_mul_2prime<16, 469762049u, 3u, 469762047u, 754974721u, 11u, 754974719u, 399692502u>(*pa, *pb, sq);
        } else {
            r = sq ? cpp_int((*pa) * (*pa)) : cpp_int((*pa) * (*pb));
        }
    }
    return (neg_a ^ neg_b) ? cpp_int(-r) : r;
}

inline cpp_int newton_recip(const cpp_int& d, uint32_t prec_bits) {
    const uint32_t dbits = static_cast<uint32_t>(boost::multiprecision::msb(d) + 1);
    const uint32_t target = std::max<uint32_t>(48u, prec_bits);
    uint32_t cur = 48u;
    const uint32_t init_sh = (dbits > 60u) ? (dbits - 60u) : 0u;
    const uint64_t dt60 = static_cast<uint64_t>(d >> init_sh) + (init_sh > 0u ? 1ull : 0ull);
    const uint32_t dt_bits = dbits - init_sh;
    cpp_int x = (cpp_int(1) << (dt_bits + cur)) / dt60;
    while (cur < target) {
        const uint32_t next = std::min(target, cur * 2u - 4u);
        const uint32_t dsh = (dbits > next + 8u) ? (dbits - (next + 8u)) : 0u;
        const cpp_int nd = (dsh > 0u) ? ((d >> dsh) + 1) : d;
        const uint32_t nd_bits = dbits - dsh;
        cpp_int prod = mul_or_sqr(nd, x, false);
        cpp_int term = (cpp_int(1) << (nd_bits + cur + 1u)) - prod;
        cpp_int x2 = mul_or_sqr(x, term, false);
        x = x2 >> (nd_bits + 2u * cur - next);
        cur = next;
    }
    if (target > prec_bits) x >>= (target - prec_bits);
    return x;
}

inline cpp_int pow2_mod(uint64_t exp_bits, const cpp_int& mod) {
    const uint64_t nbits = static_cast<uint64_t>(boost::multiprecision::msb(mod)) + 1ull;
    if (exp_bits < nbits) return cpp_int(1) << static_cast<unsigned>(exp_bits);
    const uint64_t delta = exp_bits - nbits;
    if (delta <= 128ull) {
        cpp_int r = (cpp_int(1) << static_cast<unsigned>(nbits)) - mod;
        for (uint64_t i = 0; i < delta; ++i) { r <<= 1; if (r >= mod) r -= mod; }
        return r;
    }
    if (nbits <= 8192ull) {
        return (cpp_int(1) << static_cast<unsigned>(exp_bits)) % mod;
    }
    const uint32_t k = static_cast<uint32_t>(delta) + 32u;
    const uint32_t sh = (nbits > k) ? static_cast<uint32_t>(nbits - k) : 0u;
    const cpp_int n_top = mod >> sh;
    const uint32_t target_prec = static_cast<uint32_t>(delta) + 16u;
    cpp_int x = newton_recip(n_top, target_prec);
    cpp_int q = x >> 16u;
    cpp_int r = (cpp_int(1) << static_cast<unsigned>(exp_bits)) - mul_or_sqr(q, mod, false);
    while (r < 0) r += mod;
    while (r >= mod) r -= mod;
    return r;
}

inline void divmod(const cpp_int& a, const cpp_int& b, cpp_int& q, cpp_int& r) {
    if (b == 0) throw std::runtime_error("division by zero");
    if (a == 0) { q = 0; r = 0; return; }
    const bool neg_a = (a < 0), neg_b = (b < 0);
    if (neg_a || neg_b) {
        cpp_int pa = neg_a ? cpp_int(-a) : a;
        cpp_int pb = neg_b ? cpp_int(-b) : b;
        divmod(pa, pb, q, r);
        if (neg_a ^ neg_b) q = -q;
        if (neg_a) r = -r;
        return;
    }
    if (a < b) { q = 0; r = a; return; }
    const uint32_t ba = static_cast<uint32_t>(boost::multiprecision::msb(a) + 1);
    const uint32_t bb = static_cast<uint32_t>(boost::multiprecision::msb(b) + 1);
    if (bb < 4096u || ba - bb < 64u) {
        boost::multiprecision::divide_qr(a, b, q, r);
        return;
    }
    const uint32_t delta = ba - bb;
    const uint32_t prec = delta + 16u;
    cpp_int u = newton_recip(b, prec);
    const uint32_t sh_a = (ba > delta + 32u) ? (ba - (delta + 32u)) : 0u;
    cpp_int a_hi = a >> sh_a;
    q = mul_or_sqr(a_hi, u, false) >> (ba + 16u - sh_a);
    r = a - mul_or_sqr(q, b, false);
    while (r < 0) { --q; r += b; }
    while (r >= b) { ++q; r -= b; }
}

inline cpp_int fast_gcd(const cpp_int& a, const cpp_int& b) {
    cpp_int aa = a < 0 ? cpp_int(-a) : a;
    cpp_int bb = b < 0 ? cpp_int(-b) : b;
    return boost::multiprecision::gcd(aa, bb);
}
#endif

inline cpp_int mul(const cpp_int& a, const cpp_int& b) { return mul_or_sqr(a, b, false); }
inline cpp_int sqr(const cpp_int& a) { return mul_or_sqr(a, a, true); }

// O(1)-bit-guarded test: returns true iff x >= 0 and x*x > n (0 big-int ops in 99.99% of calls!)
inline bool sq_gt(const cpp_int& x, const cpp_int& n) {
    if (x <= 0) return false;
    if (n < 0) return true;
    const uint64_t bx = bit_len(x);
    const uint64_t bn = bit_len(n);
    if (2ull * (bx - 1ull) >= bn) return true;   // x >= 2^(bx-1) => x^2 >= 2^(2bx-2) >= 2^bn > n
    if (2ull * bx < bn) return false;            // x < 2^bx => x^2 < 2^(2bx) <= 2^(bn-1) <= n
    return sqr(x) > n;
}

inline cpp_int powz_fast(const cpp_int& b_in, unsigned e) {
    if (e == 0u) return 1;
    if (e == 1u) return b_in;
    if (b_in == 0) return 0;
    if (b_in == 1) return 1;
    if (b_in == -1) return (e & 1u) ? cpp_int(-1) : cpp_int(1);
    if (b_in == 2) return cpp_int(1) << e;
    const bool neg = (b_in < 0);
    cpp_int base = neg ? cpp_int(-b_in) : b_in;
    unsigned tz = boost::multiprecision::lsb(base);
    if (tz > 0u) base >>= tz;
    cpp_int v = 1;
    if (base > 1) {
        // Left-to-right binary powering keeps small-base multiplies unbalanced-cheap!
        unsigned top = 31u;
        while (top > 0u && ((e >> top) & 1u) == 0u) --top;
        v = base;
        for (int i = static_cast<int>(top) - 1; i >= 0; --i) {
            v = sqr(v);
            if (((e >> i) & 1u) != 0u) v = mul(v, base);
        }
    }
    if (tz > 0u) v <<= static_cast<unsigned>(tz * e);
    return (neg && (e & 1u)) ? cpp_int(-v) : v;
}

} // namespace fast_bigmul

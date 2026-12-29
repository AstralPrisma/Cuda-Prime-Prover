// SPDX-License-Identifier: MIT
#pragma once
#include "expression.hpp"
#include <chrono>
#include <cmath>
#include <map>
#include <set>

namespace cpprove {

inline bool prime64(const Z &n) {
  if (n < 2)
    return false;
  for (unsigned p : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) {
    if (n == p)
      return true;
    if (n % p == 0)
      return false;
  }
  Z d = n - 1;
  unsigned s = boost::multiprecision::lsb(d);
  d >>= s;
  for (uint64_t b : {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL,
                     1795265022ULL}) {
    Z a = b % n;
    if (a == 0)
      continue;
    Z x = boost::multiprecision::powm(a, d, n);
    if (x == 1 || x == n - 1)
      continue;
    bool pass = false;
    for (unsigned i = 1; i < s; ++i) {
      x = (x * x) % n;
      if (x == n - 1) {
        pass = true;
        break;
      }
    }
    if (!pass)
      return false;
  }
  return true;
}

struct Helper {
  int sign;
  Tree tree;
};

struct Factor {
  Z q;
  unsigned exponent = 0;
  bool proven = false;
  Tree structure;
  bool assumed = false, helper = false;
};

struct Side {
  Z value, F = 1, remainder;
  std::vector<Factor> factors;
  bool sufficient = false, complete = false, budget_exhausted = false;
  bool cubic_sufficient = false;
  size_t cubic_factors_needed = 0;
};

// Fast O(n log n) exact floor(sqrt(x)) for arbitrary-precision non-negative Z.
inline Z fast_isqrt(const Z &x) {
  if (x <= 0)
    return Z(0);
#ifdef CPPPROVER_USE_GMP
  if (bits(x) >= 2048u) {
    mpz_t zx, zr;
    mpz_init(zx);
    mpz_init(zr);
    fast_bigmul::cpp_int_to_mpz(x, zx);
    mpz_sqrt(zr, zx);
    Z r = fast_bigmul::mpz_to_cpp_int(zr);
    mpz_clear(zx);
    mpz_clear(zr);
    return r;
  }
#endif
  const unsigned bx = bits(x);
  if (bx <= 4096u)
    return boost::multiprecision::sqrt(x);
  unsigned sh = (bx > 60u) ? ((bx - 60u) & ~1u) : 0u;
  uint64_t top = (x >> sh).convert_to<uint64_t>();
  uint64_t y64 = static_cast<uint64_t>(std::sqrt(static_cast<double>(top)));
  while ((y64 + 1ull) <= 0xFFFFFFFFull && (y64 + 1ull) * (y64 + 1ull) <= top)
    ++y64;
  while (y64 * y64 > top)
    --y64;
  if (y64 == 0ull)
    y64 = 1ull;
  unsigned cur_prec = 28u;
  Z z = Z(y64);
  while (sh > 0u) {
    unsigned step = std::min<unsigned>(sh, (cur_prec - 2u) * 2u);
    step &= ~1u;
    if (step == 0u)
      step = sh;
    sh -= step;
    z <<= (step / 2u);
    Z x_hi = (sh > 0u) ? Z(x >> sh) : x;
    Z q, r;
    fast_divmod(x_hi, z, q, r);
    z = (z + q) >> 1;
    cur_prec += step / 2u;
  }
  // Guarantee z >= floor(sqrt(x)) via one full-width AM-GM Newton step, then descend monotonically.
  {
    Z q, r;
    fast_divmod(x, z, q, r);
    z = (z + q) >> 1;
  }
  for (;;) {
    Z q, r;
    fast_divmod(x, z, q, r);
    Z next = (z + q) >> 1;
    if (next >= z)
      break;
    z = std::move(next);
  }
  while (fast_sqr(z) > x)
    --z;
  while (fast_sqr(z + 1) <= x)
    ++z;
  return z;
}

// Exact test whether signed big integer x is a perfect square.
// Rejects >99% of non-squares in O(1)/zero-copy mod-64 & mod-315 QR filters before calling fast_isqrt.
inline bool is_perfect_square(const Z &x, Z *root_out = nullptr) {
  if (x < 0)
    return false;
  if (x == 0) {
    if (root_out)
      *root_out = 0;
    return true;
  }
  const uint32_t low64 = static_cast<uint32_t>(x.backend().limbs()[0] & 63u);
  constexpr uint64_t QR64_MASK =
      (1ull << 0) | (1ull << 1) | (1ull << 4) | (1ull << 9) |
      (1ull << 16) | (1ull << 17) | (1ull << 25) | (1ull << 33) |
      (1ull << 36) | (1ull << 41) | (1ull << 49) | (1ull << 57);
  if (((QR64_MASK >> low64) & 1ull) == 0ull)
    return false;
  const uint64_t r315 = fast_bigmul::mod_u64_abs(x, 315ull);
  const uint64_t r9 = r315 % 9ull;
  if (r9 != 0ull && r9 != 1ull && r9 != 4ull && r9 != 7ull)
    return false;
  const uint64_t r5 = r315 % 5ull;
  if (r5 != 0ull && r5 != 1ull && r5 != 4ull)
    return false;
  const uint64_t r7 = r315 % 7ull;
  if (r7 != 0ull && r7 != 1ull && r7 != 2ull && r7 != 4ull)
    return false;
  Z rt = fast_isqrt(x);
  if (fast_sqr(rt) == x) {
    if (root_out)
      *root_out = std::move(rt);
    return true;
  }
  return false;
}

inline Z powz(const Z &b, unsigned e) {
  return fast_bigmul::powz_fast(b, e);
}

inline double factor_weight_bits(const Factor &f) {
  if (f.q <= 1)
    return 0.0;
  if (f.q == 2)
    return static_cast<double>(f.exponent);
  if (bits(f.q) <= 53)
    return static_cast<double>(f.exponent) * std::log2(static_cast<double>(f.q.convert_to<uint64_t>()));
  return static_cast<double>(f.exponent) * (static_cast<double>(bits(f.q)) - 0.5);
}

inline std::pair<Z, unsigned> strip_structural(const Tree &t, const Z &q) {
  if (t->v == q)
    return {Z(1), 1};
  if (t->op == "*") {
    auto a = strip_structural(t->args[0], q),
         b = strip_structural(t->args[1], q);
    return {fast_mul(a.first, b.first), a.second + b.second};
  }
  if (t->op == "^" && t->args[1]->v >= 0 && t->args[1]->v <= UINT32_MAX) {
    auto a = strip_structural(t->args[0], q);
    unsigned e = t->args[1]->v.convert_to<unsigned>();
    if (a.second)
      return {powz(a.first, e), a.second * e};
  }
  if (t->v >= q && bits(t->v) <= 65536) {
    Z rest = t->v;
    unsigned e = 0;
    if (q == 2) {
      e = boost::multiprecision::lsb(rest);
      rest >>= e;
    } else {
      Z quo, rem;
      while (rest >= q) {
        fast_divmod(rest, q, quo, rem);
        if (rem != 0)
          break;
        rest = std::move(quo);
        ++e;
      }
    }
    if (e)
      return {rest, e};
  }
  return {t->v, 0};
}

inline const std::vector<unsigned> &small_primes() {
  static auto ps = []() {
    std::vector<uint8_t> c(10001, 0);
    std::vector<unsigned> p;
    p.reserve(1230);
    for (unsigned i = 2; i <= 10000; ++i)
      if (!c[i]) {
        p.push_back(i);
        if (i * i <= 10000)
          for (unsigned j = i * i; j <= 10000; j += i)
            c[j] = 1;
      }
    return p;
  }();
  return ps;
}

struct SmallPrimeBatch {
  uint32_t prod;
  uint16_t begin, end;
};

// Batched 32-bit products of odd small primes <= 10000 for ultra-fast zero-copy limb-scan trial division!
inline const std::vector<SmallPrimeBatch> &small_prime_batches() {
  static auto bs = []() {
    const auto &ps = small_primes();
    std::vector<SmallPrimeBatch> out;
    size_t i = 1; // skip p = 2 (handled by lsb)
    while (i < ps.size()) {
      uint64_t prod = 1;
      uint16_t start = static_cast<uint16_t>(i);
      while (i < ps.size() && prod * ps[i] <= 0xFFFFFFFFull) {
        prod *= ps[i++];
      }
      out.push_back({static_cast<uint32_t>(prod), start, static_cast<uint16_t>(i)});
    }
    return out;
  }();
  return bs;
}

using SmallFactorMap = std::map<uint64_t, int64_t>;

// Factor the small operands before expanding their powers. Returning true means
// every factor is a deterministically proven uint64 prime. The caller still
// reconstructs and compares the entire product against the expanded N +/- 1.
inline bool factor_structure(const Tree &t, SmallFactorMap &out) {
  if (t->v == 0)
    return false;
  Z value = t->v < 0 ? Z(-t->v) : t->v;
  if (value == 1)
    return true;
  if (t->op == "neg")
    return factor_structure(t->args[0], out);
  if (t->op == "*" || t->op == "/") {
    SmallFactorMap left, right;
    if (!factor_structure(t->args[0], left) ||
        !factor_structure(t->args[1], right))
      return false;
    for (auto [q, e] : left)
      out[q] += e;
    for (auto [q, e] : right)
      out[q] += (t->op == "*" ? e : -e);
    return true;
  }
  if (t->op == "^" || t->op == "pow") {
    SmallFactorMap base;
    if (!factor_structure(t->args[0], base))
      return false;
    uint64_t exponent = t->args[1]->v.convert_to<uint64_t>();
    for (auto [q, e] : base)
      out[q] += e * static_cast<int64_t>(exponent);
    return true;
  }
  if (t->op == "!" || t->op == "#") {
    unsigned n = t->args[0]->v.convert_to<unsigned>();
    std::vector<uint8_t> composite(n + 1, 0);
    for (unsigned q = 2; q <= n; ++q)
      if (!composite[q]) {
        if (uint64_t(q) * q <= n)
          for (unsigned j = q * q; j <= n; j += q)
            composite[j] = 1;
        uint64_t exponent = 1;
        if (t->op == "!") {
          exponent = 0;
          for (uint64_t power = q; power <= n;) {
            exponent += n / power;
            if (power > n / q)
              break;
            power *= q;
          }
        }
        out[q] += static_cast<int64_t>(exponent);
      }
    return true;
  }
  if (bits(value) > 64)
    return false;
  uint64_t rest = value.convert_to<uint64_t>();
  for (unsigned q : small_primes()) {
    if (uint64_t(q) > rest / q)
      break;
    while (rest % q == 0) {
      ++out[q];
      rest /= q;
    }
  }
  if (rest > 1) {
    if (!prime64(Z(rest)))
      return false;
    ++out[rest];
  }
  return true;
}

inline void flatten_additive_terms(const Tree &t, int sgn,
                                   std::vector<std::pair<int, Tree>> &out) {
  if (t->op == "+") {
    flatten_additive_terms(t->args[0], sgn, out);
    flatten_additive_terms(t->args[1], sgn, out);
  } else if (t->op == "-") {
    flatten_additive_terms(t->args[0], sgn, out);
    flatten_additive_terms(t->args[1], -sgn, out);
  } else if (t->op == "neg") {
    flatten_additive_terms(t->args[0], -sgn, out);
  } else {
    out.push_back({sgn, t});
  }
}

// Best-effort partial extractor of proven uint64 prime powers dividing |t->v|.
// Unlike factor_structure(), this succeeds even when a multiplicative coefficient is >64 bits
// (e.g. C*10^162894 where C is 80+ bits, or nested additive expressions).
// Every returned key q is guaranteed prime64(q) and e > 0; caller still verifies exact rem == 0!
inline void extract_known_small_factors(const Tree &t, SmallFactorMap &out,
                                        unsigned depth = 0) {
  if (!t || t->v == 0 || depth > 64u)
    return;
  Z value = t->v < 0 ? Z(-t->v) : t->v;
  if (value == 1)
    return;
  if (t->op == "neg") {
    extract_known_small_factors(t->args[0], out, depth + 1u);
    return;
  }
  if (t->op == "*") {
    SmallFactorMap left, right;
    extract_known_small_factors(t->args[0], left, depth + 1u);
    extract_known_small_factors(t->args[1], right, depth + 1u);
    for (auto [q, e] : left)
      out[q] += e;
    for (auto [q, e] : right)
      out[q] += e;
    return;
  }
  if (t->op == "/") {
    SmallFactorMap denom;
    if (!factor_structure(t->args[1], denom))
      return;
    SmallFactorMap num;
    extract_known_small_factors(t->args[0], num, depth + 1u);
    for (auto [q, e] : denom) {
      auto it = num.find(q);
      if (it != num.end())
        it->second -= e;
    }
    for (auto [q, e] : num)
      if (e > 0)
        out[q] += e;
    return;
  }
  if (t->op == "^" || t->op == "pow") {
    if (t->args[1]->v <= 0 || t->args[1]->v > 33554432)
      return;
    SmallFactorMap base;
    extract_known_small_factors(t->args[0], base, depth + 1u);
    const uint64_t exp = t->args[1]->v.convert_to<uint64_t>();
    for (auto [q, e] : base) {
      if (e > 0 && static_cast<uint64_t>(e) <= 33554432ull / exp)
        out[q] += e * static_cast<int64_t>(exp);
    }
    return;
  }
  if (t->op == "!" || t->op == "#") {
    SmallFactorMap exact;
    if (factor_structure(t, exact)) {
      for (auto [q, e] : exact)
        if (e > 0)
          out[q] += e;
    }
    return;
  }
  if (t->op == "+" || t->op == "-") {
    std::vector<std::pair<int, Tree>> terms;
    flatten_additive_terms(t, 1, terms);
    bool have = false;
    SmallFactorMap common;
    for (const auto &item : terms) {
      if (item.second->v == 0)
        continue;
      SmallFactorMap cur;
      extract_known_small_factors(item.second, cur, depth + 1u);
      if (!have) {
        common = std::move(cur);
        have = true;
      } else {
        for (auto it = common.begin(); it != common.end();) {
          auto jt = cur.find(it->first);
          if (jt == cur.end() || jt->second <= 0) {
            it = common.erase(it);
          } else {
            it->second = std::min(it->second, jt->second);
            ++it;
          }
        }
      }
      if (common.empty())
        break;
    }
    for (auto [q, e] : common)
      if (e > 0)
        out[q] += e;
    return;
  }
  if (bits(value) <= 64u) {
    SmallFactorMap exact;
    if (factor_structure(t, exact)) {
      for (auto [q, e] : exact)
        if (e > 0)
          out[q] += e;
    }
    return;
  }
  if (bits(value) <= 4096u) {
    unsigned tz = boost::multiprecision::lsb(value);
    if (tz > 0u) {
      out[2] += static_cast<int64_t>(tz);
      value >>= tz;
    }
    const auto &ps = small_primes();
    for (const auto &batch : small_prime_batches()) {
      if (value <= 1)
        break;
      const uint64_t rem_b = fast_bigmul::mod_u64_abs(value, batch.prod);
      const uint64_t g =
          (rem_b == 0ull) ? batch.prod : fast_bigmul::gcd_u64(rem_b, batch.prod);
      if (g > 1ull) {
        for (uint16_t idx = batch.begin; idx < batch.end && value > 1; ++idx) {
          if (g % ps[idx] == 0ull) {
            Z qp, qr;
            while (value > 1 && fast_bigmul::mod_u64_abs(value, ps[idx]) == 0ull) {
              fast_divmod(value, Z(ps[idx]), qp, qr);
              value = std::move(qp);
              ++out[ps[idx]];
            }
          }
        }
      }
    }
  }
}

// Check gcd(F, R) == 1 in O(|factors|) when F = prod q_i^{e_i} with prime q_i.
inline bool is_coprime_to_primes(const Z &R, const std::vector<Factor> &fs) {
  if (R <= 0)
    return false;
  for (const auto &f : fs) {
    if (f.q < 2 || f.exponent == 0)
      return false;
    if (f.q == 2) {
      if ((R & 1) == 0)
        return false;
    } else if (bits(f.q) <= 32u) {
      if (fast_bigmul::mod_u64_abs(R, f.q.convert_to<uint32_t>()) == 0ull)
        return false;
    } else {
      Z quo, rem;
      fast_divmod(R, f.q, quo, rem);
      if (rem == 0)
        return false;
    }
  }
  return true;
}

// ==================== BLS75 Theorem 5 (N-1 Cubic-Root Criterion) ====================
// Brillhart-Lehmer-Selfridge (1975), Theorem 5 (Math. Comp. 29 (1975), p. 623):
// Let N >= 3 be odd, N - 1 = F1 * R1 with:
//   (1) F1 >= 2 EVEN (2 | F1), completely factored into proven (or assumed) prime powers;
//   (2) gcd(F1, R1) == 1 (every chosen prime q brings its FULL valuation q^{v_q(N-1)}, so R1 is ODD);
//   (3) Each prime q | F1 has witness a_q with a_q^(N-1) == 1 (mod N) and gcd(a_q^((N-1)/q) - 1, N) == 1;
//   (4) B1 >= 1 (default B1 = 1: vacuous since every prime p|N with p==1 (mod F1) has p >= F1+1;
//       if B1 > 1, requires every prime p|N to satisfy p >= B1*F1 + 1);
//   (5) Write R1 = 2 * F1 * s + r with 0 <= r < 2 * F1 (r is ODD since R1 is odd);
//   (6) Strict upper bound: N < (B1 * F1 + 1) * (2 * F1^2 + (r - B1) * F1 + 1);
//   (7) Either s == 0, OR (s > 0 and signed Delta = r^2 - 8*s is NOT a perfect square).
// Then N is deterministically PRIME. If s > 0 and Delta = t^2 is a perfect square,
// then d = ((r - t)/2) * F1 + 1 satisfies 1 < d < N and d | N (deterministically COMPOSITE).
struct Bls5Eval {
  bool valid_preconditions = false;
  bool bound_ok = false;
  bool disc_is_square = false;
  bool sufficient = false;
  Z R1 = 0, s = 0, r = 0, delta = 0, B1 = 1;
  Z algebraic_factor = 0;
};

inline Bls5Eval eval_bls5(const Z &n, const Z &F1, const Z &B1 = 1,
                          const std::vector<Factor> *known_factors = nullptr,
                          bool check_discriminant = true) {
  Bls5Eval out;
  out.B1 = B1;
  if (n < 3 || (n & 1) == 0 || F1 < 2 || (F1 & 1) != 0 || B1 < 1)
    return out;
  const Z nm1 = n - 1;
  Z rem;
  fast_divmod(nm1, F1, out.R1, rem);
  if (rem != 0 || out.R1 < 1 || (out.R1 & 1) == 0)
    return out;
  if (known_factors) {
    if (!is_coprime_to_primes(out.R1, *known_factors))
      return out;
  } else {
    if (gcd(F1, out.R1) != 1)
      return out;
  }
  out.valid_preconditions = true;

  const Z twoF1 = F1 << 1;
  fast_divmod(out.R1, twoF1, out.s, out.r);
  // Fast bit-length pre-filter before exact big-int bound multiplication:
  // (B1*F1 + 1)*(2*F1^2 + (r - B1)*F1 + 1) < (2*B1*F1)*(4*F1^2) = 8*B1*F1^3
  if (3ull * bits(F1) + bits(B1) + 4ull < bits(n)) {
    out.bound_ok = false;
    return out;
  }
  const Z term1 = fast_mul(B1, F1) + 1;
  const Z f1_sq2 = fast_sqr(F1) << 1;
  const Z r_minus_b = out.r - B1;
  const Z term2 = f1_sq2 + fast_mul(r_minus_b, F1) + 1;
  if (term2 <= 0) {
    out.bound_ok = false;
    return out;
  }
  const Z bound = fast_mul(term1, term2);
  out.bound_ok = (n < bound);
  if (!out.bound_ok)
    return out;

  if (check_discriminant) {
    out.delta = fast_sqr(out.r) - (out.s << 3);
    if (out.s > 0 && out.delta >= 0) {
      Z t;
      if (is_perfect_square(out.delta, &t)) {
        out.disc_is_square = true;
        if (out.r > t && ((out.r - t) & 1) == 0) {
          Z d1 = fast_mul((out.r - t) >> 1, F1) + 1;
          if (d1 > 1 && d1 < n) {
            Z qchk, rchk;
            fast_divmod(n, d1, qchk, rchk);
            if (rchk == 0)
              out.algebraic_factor = std::move(d1);
          }
        }
      }
    }
    out.sufficient = !out.disc_is_square;
  } else {
    out.sufficient = true;
  }
  return out;
}

// ==================== BLS75 Theorem 17 / 19 (N+1 Cubic-Root Criterion) ====================
// Brillhart-Lehmer-Selfridge (1975), Theorems 17 & 19 (Math. Comp. 29 (1975), pp. 631-632),
// strengthened with BOTH signed remainder branches (k = 0 and k = -1) so the full 2*F2^3 bound
// holds uniformly for ALL r in [1, 2*F2 - 1] (including r ~ 2*F2 such as 10^(2m) - C*10^(m-r) - 1):
// Let N >= 5 be odd, N + 1 = F2 * R2 with:
//   (1) F2 >= 4 EVEN (2 | F2), completely factored into proven (or assumed) prime powers;
//   (2) gcd(F2, R2) == 1 (every chosen prime q brings its FULL valuation q^{v_q(N+1)}, so R2 is ODD);
//   (3) Single Lucas sequence (P, Q) with D = P^2 - 4*Q satisfies gcd(2*Q*D, N) == 1,
//       Jacobi(D, N) == -1, U_{N+1}(P, Q) == 0 (mod N), and gcd(U_{(N+1)/q}(P, Q), N) == 1 for all q | F2;
//       (Thus every divisor d | N satisfies d == Jacobi(D, d) (mod F2), and any N = d1 * d2 has
//        d1 = a*F2 - 1, d2 = b*F2 + 1 with a, b >= B2 and a - b odd, hence a*b even.)
//   (4) B2 >= 1 (default B2 = 1: vacuous since F2 >= 4 and every odd prime p | N has p >= 3,
//       p == +-1 (mod F2) => p >= F2 - 1, so a >= 1 and b >= 1);
//   (5) Write R2 = 2 * F2 * s + r with 1 <= r < 2 * F2 (r is ODD since R2 is odd);
//   (6) Strict upper bound covering BOTH k >= 1 and k <= -2:
//         N < min( (B2*F2 + 1) * (2*F2^2 + (B2 + r)*F2 - 1),
//                  (B2*F2 - 1) * (4*F2^2 + (B2 - r)*F2 + 1) );
//   (7) Discriminant k =  0: s == 0, OR Delta_plus  = r^2 + 8*s is NOT a perfect square;
//   (8) Discriminant k = -1:            Delta_minus = (2*F2 - r)^2 + 8*(s + 1) is NOT a perfect square.
// Then N is deterministically PRIME. If either discriminant equals t^2 (with s > 0 for k = 0),
// then d1 = a*F2 - 1 satisfies 1 < d1 < N and d1 | N (deterministically COMPOSITE).
struct Bls19Eval {
  bool valid_preconditions = false;
  bool bound_ok = false;
  bool disc_plus_is_square = false;
  bool disc_minus_is_square = false;
  bool sufficient = false;
  Z R2 = 0, s = 0, r = 0, delta_plus = 0, delta_minus = 0, B2 = 1;
  Z algebraic_factor = 0;
};

inline Bls19Eval eval_bls19(const Z &n, const Z &F2, const Z &B2 = 1,
                            const std::vector<Factor> *known_factors = nullptr,
                            bool check_discriminant = true) {
  Bls19Eval out;
  out.B2 = B2;
  if (n < 5 || (n & 1) == 0 || F2 < 4 || (F2 & 1) != 0 || B2 < 1)
    return out;
  const Z np1 = n + 1;
  Z rem;
  fast_divmod(np1, F2, out.R2, rem);
  if (rem != 0 || out.R2 < 1 || (out.R2 & 1) == 0)
    return out;
  if (known_factors) {
    if (!is_coprime_to_primes(out.R2, *known_factors))
      return out;
  } else {
    if (gcd(F2, out.R2) != 1)
      return out;
  }
  out.valid_preconditions = true;

  const Z twoF2 = F2 << 1;
  fast_divmod(out.R2, twoF2, out.s, out.r);
  if (3ull * bits(F2) + bits(B2) + 4ull < bits(n)) {
    out.bound_ok = false;
    return out;
  }
  const Z b2f2 = fast_mul(B2, F2);
  const Z f2_sq = fast_sqr(F2);
  const Z t_pos_2 = (f2_sq << 1) + fast_mul(B2 + out.r, F2) - 1;
  const Z t_neg_2 = (f2_sq << 2) + fast_mul(B2 - out.r, F2) + 1;
  if (b2f2 <= 1 || t_pos_2 <= 0 || t_neg_2 <= 0) {
    out.bound_ok = false;
    return out;
  }
  const Z bound_pos = fast_mul(b2f2 + 1, t_pos_2);
  const Z bound_neg = fast_mul(b2f2 - 1, t_neg_2);
  const Z bound = (bound_pos < bound_neg) ? bound_pos : bound_neg;
  out.bound_ok = (n < bound);
  if (!out.bound_ok)
    return out;

  if (check_discriminant) {
    out.delta_plus = fast_sqr(out.r) + (out.s << 3);
    if (out.s > 0) {
      Z t;
      if (is_perfect_square(out.delta_plus, &t)) {
        out.disc_plus_is_square = true;
        if (t > out.r && ((t + out.r) & 1) == 0) {
          Z a = (t + out.r) >> 1;
          Z d1 = fast_mul(a, F2) - 1;
          if (d1 > 1 && d1 < n) {
            Z qchk, rchk;
            fast_divmod(n, d1, qchk, rchk);
            if (rchk == 0)
              out.algebraic_factor = std::move(d1);
          }
        }
      }
    }
    const Z r_comp = twoF2 - out.r;
    out.delta_minus = fast_sqr(r_comp) + ((out.s + 1) << 3);
    {
      Z t;
      if (is_perfect_square(out.delta_minus, &t)) {
        out.disc_minus_is_square = true;
        if (out.algebraic_factor == 0 && t > r_comp && ((t - r_comp) & 1) == 0) {
          Z a = (t - r_comp) >> 1;
          Z d1 = fast_mul(a, F2) - 1;
          if (d1 > 1 && d1 < n) {
            Z qchk, rchk;
            fast_divmod(n, d1, qchk, rchk);
            if (rchk == 0)
              out.algebraic_factor = std::move(d1);
          }
        }
      }
    }
    out.sufficient = !out.disc_plus_is_square && !out.disc_minus_is_square;
  } else {
    out.sufficient = true;
  }
  return out;
}

// Fast bound-only check for BLS75 Theorem 17/19 (used inside Morrison same-sequence accumulation;
// caller MUST still run full eval_bls19() with coprimality + both discriminants before claiming PRIME).
inline bool bls19_bound_only(const Z &n, const Z &F2, const Z &B2 = 1) {
  if (n < 5 || (n & 1) == 0 || F2 < 4 || (F2 & 1) != 0 || B2 < 1)
    return false;
  if (3ull * bits(F2) + bits(B2) + 4ull < bits(n))
    return false;
  Z R2, rem;
  fast_divmod(n + 1, F2, R2, rem);
  if (rem != 0 || R2 < 1 || (R2 & 1) == 0)
    return false;
  Z s, r;
  fast_divmod(R2, F2 << 1, s, r);
  const Z b2f2 = fast_mul(B2, F2);
  const Z f2_sq = fast_sqr(F2);
  const Z t_pos_2 = (f2_sq << 1) + fast_mul(B2 + r, F2) - 1;
  const Z t_neg_2 = (f2_sq << 2) + fast_mul(B2 - r, F2) + 1;
  if (b2f2 <= 1 || t_pos_2 <= 0 || t_neg_2 <= 0)
    return false;
  const Z bound_pos = fast_mul(b2f2 + 1, t_pos_2);
  const Z bound_neg = fast_mul(b2f2 - 1, t_neg_2);
  const Z bound = (bound_pos < bound_neg) ? bound_pos : bound_neg;
  return n < bound;
}

// Check if a prime factor f in Side s carries its full valuation in s.value (so gcd(f.q^e, s.value/f.q^e) == 1).
inline bool is_unitary_in_side(const Side &s, const Factor &f) {
  if (f.q < 2 || f.exponent == 0)
    return false;
  if (f.q == 2)
    return (s.remainder & 1) != 0;
  if (bits(f.q) <= 32u)
    return fast_bigmul::mod_u64_abs(s.remainder, f.q.convert_to<uint32_t>()) != 0ull;
  Z q, r;
  fast_divmod(s.remainder, f.q, q, r);
  return r != 0;
}

struct Bls5Subset {
  std::vector<Factor> factors;
  Z F = 1;
  Bls5Eval eval;
};

// Minimal factor subset selector for BLS75 Theorem 5 (N-1 cubic):
// Always includes full 2^{v_2(N-1)} to guarantee F1 even and gcd(F1, R1) == 1,
// then greedily merges largest unitary proven/assumed odd factors until bound_ok holds.
inline Bls5Subset select_bls5_subset(const Side &s, const Z &n, const Z &B1 = 1) {
  Bls5Subset res;
  if (n < 3 || (n & 1) == 0)
    return res;
  bool found2 = false;
  Factor f2;
  std::vector<Factor> odds;
  std::set<Z> seen;
  for (const auto &f : s.factors) {
    if (!(f.proven || f.assumed))
      continue;
    if (!is_unitary_in_side(s, f))
      continue;
    if (!seen.insert(f.q).second)
      continue;
    if (f.q == 2) {
      f2 = f;
      found2 = true;
    } else {
      odds.push_back(f);
    }
  }
  if (!found2)
    return res;
  std::sort(odds.begin(), odds.end(), [](const Factor &a, const Factor &b) {
    return factor_weight_bits(a) > factor_weight_bits(b);
  });

  res.factors.push_back(f2);
  res.F = Z(1) << f2.exponent;
  res.eval = eval_bls5(n, res.F, B1, &res.factors, true);
  if (res.eval.bound_ok && (res.eval.sufficient || res.eval.algebraic_factor > 1))
    return res;

  for (const auto &f : odds) {
    res.factors.push_back(f);
    res.F = fast_mul(res.F, powz(f.q, f.exponent));
    res.eval = eval_bls5(n, res.F, B1, &res.factors, true);
    if (res.eval.bound_ok && (res.eval.sufficient || res.eval.algebraic_factor > 1))
      return res;
  }
  return res;
}

struct Bls19Subset {
  std::vector<Factor> factors;
  Z F = 1;
  Bls19Eval eval;
};

// Minimal factor subset selector for BLS75 Theorem 17/19 (N+1 cubic):
// Always includes full 2^{v_2(N+1)} to guarantee F2 even and gcd(F2, R2) == 1,
// then greedily merges largest unitary proven/assumed odd factors until bound_ok holds.
inline Bls19Subset select_bls19_subset(const Side &s, const Z &n, const Z &B2 = 1) {
  Bls19Subset res;
  if (n < 5 || (n & 1) == 0)
    return res;
  bool found2 = false;
  Factor f2;
  std::vector<Factor> odds;
  std::set<Z> seen;
  for (const auto &f : s.factors) {
    if (!(f.proven || f.assumed))
      continue;
    if (!is_unitary_in_side(s, f))
      continue;
    if (!seen.insert(f.q).second)
      continue;
    if (f.q == 2) {
      f2 = f;
      found2 = true;
    } else {
      odds.push_back(f);
    }
  }
  if (!found2)
    return res;
  std::sort(odds.begin(), odds.end(), [](const Factor &a, const Factor &b) {
    return factor_weight_bits(a) > factor_weight_bits(b);
  });

  res.factors.push_back(f2);
  res.F = Z(1) << f2.exponent;
  if (res.F >= 4) {
    res.eval = eval_bls19(n, res.F, B2, &res.factors, true);
    if (res.eval.bound_ok && (res.eval.sufficient || res.eval.algebraic_factor > 1))
      return res;
  }

  for (const auto &f : odds) {
    res.factors.push_back(f);
    res.F = fast_mul(res.F, powz(f.q, f.exponent));
    if (res.F >= 4) {
      res.eval = eval_bls19(n, res.F, B2, &res.factors, true);
      if (res.eval.bound_ok && (res.eval.sufficient || res.eval.algebraic_factor > 1))
        return res;
    }
  }
  return res;
}

inline void update_side_cubic(Side &s, const Z &n, int sign) {
  s.cubic_sufficient = false;
  s.cubic_factors_needed = 0;
  if (n < 3 || (n & 1) == 0 || s.F < 2)
    return;
  if (3ull * bits(s.F) + 4ull < bits(n))
    return;
  if (sign == -1) {
    auto sub = select_bls5_subset(s, n, 1);
    if (sub.eval.bound_ok && (sub.eval.sufficient || sub.eval.algebraic_factor > 1)) {
      s.cubic_sufficient = true;
      s.cubic_factors_needed = sub.factors.size();
    }
  } else if (sign == 1) {
    auto sub = select_bls19_subset(s, n, 1);
    if (sub.eval.bound_ok && (sub.eval.sufficient || sub.eval.algebraic_factor > 1)) {
      s.cubic_sufficient = true;
      s.cubic_factors_needed = sub.factors.size();
    }
  }
}

inline Z balanced_product(const std::vector<Z> &values, size_t begin,
                          size_t end) {
  if (begin == end)
    return 1;
  if (end - begin == 1)
    return values[begin];
  size_t middle = (begin + end) / 2;
  return fast_mul(balanced_product(values, begin, middle),
                  balanced_product(values, middle, end));
}

inline void collect(const Tree &t, std::vector<Tree> &out) {
  if (t->op == "*") {
    collect(t->args[0], out);
    collect(t->args[1], out);
  } else if (t->op == "^" && t->args[1]->v > 0) {
    collect(t->args[0], out);
  } else if (t->op == "/") {
    collect(t->args[0], out);
  } else if (t->op == "!" || t->op == "#") {
    unsigned cap = t->args[0]->v.convert_to<unsigned>();
    std::vector<uint8_t> composite(cap + 1, 0);
    for (unsigned p = 2; p <= cap; ++p)
      if (!composite[p]) {
        out.push_back(std::make_shared<Node>(Node{Z(p), "", {}}));
        if (uint64_t(p) * p <= cap)
          for (unsigned j = p * p; j <= cap; j += p)
            composite[j] = 1;
      }
  } else if (t->v > 1)
    out.push_back(t);
}

inline Side analyze_side(const Tree &t, int sign,
                         const std::vector<Tree> &hints = {},
                         const std::vector<Helper> &helpers = {},
                         bool trust = false, unsigned budget_ms = 2000) {
  Side s;
  s.value = t->v + sign;
  s.remainder = s.value;
  if (s.value < 2)
    return s;
  std::vector<Tree> candidates;
  auto start = std::chrono::steady_clock::now();
  auto budget = [&]() {
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start)
            .count() >= budget_ms)
      s.budget_exhausted = true;
    return !s.budget_exhausted;
  };
  Tree source;
  if (sign == -1 && t->op == "+") {
    if (t->args[1]->v == 1)
      source = t->args[0];
    else if (t->args[0]->v == 1)
      source = t->args[1];
  }
  if (sign == 1 && t->op == "-" && t->args[1]->v == 1)
    source = t->args[0];
  candidates.insert(candidates.end(), hints.begin(), hints.end());

  auto remove = [&](const Z &q, Tree tree = {}, bool helper = false) {
    if (q < 2 || q > s.remainder)
      return;
    // Fast zero-copy divisibility test for 32-bit q
    if (bits(q) <= 32) {
      const uint32_t q32 = q.convert_to<uint32_t>();
      if (fast_bigmul::mod_u64_abs(s.remainder, q32) != 0ull)
        return;
    } else {
      Z quo0, rem0;
      fast_divmod(s.remainder, q, quo0, rem0);
      if (rem0 != 0)
        return;
    }
    const bool ignore_budget = helper; // [BUG-1 FIX] explicit helpers must never be truncated by discovery budget!
    unsigned e = 0;
    if (q == 2) {
      e = boost::multiprecision::lsb(s.remainder);
      s.remainder >>= e;
    } else {
      std::vector<std::pair<Z, unsigned>> powers;
      Z block = q;
      unsigned step = 1;
      Z quo, rem;
      while (block <= s.remainder) {
        fast_divmod(s.remainder, block, quo, rem);
        if (rem != 0)
          break;
        s.remainder = std::move(quo);
        e += step;
        powers.push_back({block, step});
        if (!ignore_budget && !budget())
          break;
        if (bits(block) * 2 - 1 > bits(s.remainder))
          break;
        block = fast_sqr(block);
        step *= 2;
      }
      for (auto it = powers.rbegin(); it != powers.rend() && (ignore_budget || budget()); ++it) {
        if (it->first <= s.remainder) {
          fast_divmod(s.remainder, it->first, quo, rem);
          if (rem == 0) {
            s.remainder = std::move(quo);
            e += it->second;
          }
        }
      }
    }
    if (e == 0)
      return;
    bool known = bits(q) <= 64 && prime64(q);
    bool assumed = helper && trust && !known;
    s.factors.push_back({q, e, known, std::move(tree), assumed, helper});
    if (known || assumed) {
      if (q == 2)
        s.F <<= e;
      else
        s.F = fast_mul(s.F, powz(q, e));
    }
  };

  // Helpers are exact, signed inputs, independent of the bounded discovery budget.
  std::set<Z> seen_helpers;
  for (auto &h : helpers)
    if (h.sign == sign) {
      auto &q = h.tree->v;
      if (q < 2)
        throw std::runtime_error("helper must be >=2");
      if (bits(q) <= 64 && !prime64(q))
        throw std::runtime_error(
            "helper is composite (uint64 deterministic test)");
      if (!seen_helpers.insert(q).second)
        continue; // deduplicate identical helper primes
      bool structural = false;
      if (source && s.remainder == s.value) {
        auto part = strip_structural(source, q);
        if (part.second) {
          Z power = powz(q, part.second);
          if (fast_mul(power, part.first) != s.value)
            throw std::runtime_error("structural helper product mismatch");
          s.remainder = part.first;
          unsigned e = part.second;
          Z quo, rem;
          while (s.remainder >= q) {
            fast_divmod(s.remainder, q, quo, rem);
            if (rem != 0)
              break;
            s.remainder = std::move(quo);
            ++e;
            power = fast_mul(power, q);
          }
          bool known = bits(q) <= 64 && prime64(q);
          s.factors.push_back({q, e, known, h.tree, trust && !known, true});
          if (known || trust)
            s.F = fast_mul(s.F, power);
          structural = true;
        }
      }
      if (!structural) {
        Z quo_chk, rem_chk;
        fast_divmod(s.value, q, quo_chk, rem_chk);
        if (rem_chk != 0)
          throw std::runtime_error(std::string("helper does not divide N") +
                                   (sign == 1 ? "+1" : "-1"));
        remove(q, h.tree, true);
      }
    }

  if (source) {
    SmallFactorMap known;
    if (factor_structure(source, known)) {
      std::vector<Z> powers;
      powers.reserve(known.size());
      uint64_t pow2_e = 0;
      for (auto [q, e] : known) {
        if (e < 0 || e > 33554432)
          throw std::runtime_error("invalid structural factor exponent");
        if (e) {
          if (q == 2)
            pow2_e = static_cast<uint64_t>(e);
          else
            powers.push_back(powz(Z(q), static_cast<unsigned>(e)));
        }
      }
      Z prod = balanced_product(powers, 0, powers.size());
      if (pow2_e > 0)
        prod <<= static_cast<unsigned>(pow2_e);
      if (prod != s.value)
        throw std::runtime_error(
            "structural factor product differs from N +/- 1");
      s.factors.clear();
      for (auto [q, e] : known)
        if (e)
          s.factors.push_back({Z(q), static_cast<unsigned>(e), true, {}});
      s.F = s.value;
      s.remainder = 1;
      s.complete = true;
      s.sufficient = sign == -1 ? fast_bigmul::sq_gt(s.F, t->v)
                                : fast_bigmul::sq_gt(s.F - 1, t->v);
      update_side_cubic(s, t->v, sign);
      return s;
    }
  }

  // Additive AST common-factor extraction (e.g. 10^325798 + 31622522613*10^162894 + 1,
  // 10^2718281 - 5*10^1631138 - 5*10^1087142 - 1, or 1 + 10^2000 + C*10^997):
  // Flatten top-level +/- terms of N +/- 1, extract proven small prime powers per term,
  // take per-prime min exponent, verify ONE exact fast_divmod(rem == 0), and strip any
  // residual valuation of those primes from the reduced remainder.
  bool extracted_common_factor = false;
  {
    std::vector<std::pair<int, Tree>> add_terms;
    if (source && (source->op == "+" || source->op == "-")) {
      flatten_additive_terms(source, 1, add_terms);
    } else if (!source && (t->op == "+" || t->op == "-")) {
      std::vector<std::pair<int, Tree>> all_terms;
      flatten_additive_terms(t, 1, all_terms);
      bool cancelled_one = false;
      for (auto &item : all_terms) {
        if (!cancelled_one &&
            ((sign == -1 && ((item.first == 1 && item.second->v == 1) ||
                             (item.first == -1 && item.second->v == -1))) ||
             (sign == 1 && ((item.first == -1 && item.second->v == 1) ||
                            (item.first == 1 && item.second->v == -1))))) {
          cancelled_one = true;
          continue;
        }
        add_terms.push_back(std::move(item));
      }
      if (!cancelled_one)
        add_terms.clear();
    }
    if (!add_terms.empty()) {
      bool have = false;
      SmallFactorMap common;
      for (const auto &item : add_terms) {
        if (item.second->v == 0)
          continue;
        SmallFactorMap cur;
        extract_known_small_factors(item.second, cur);
        if (!have) {
          common = std::move(cur);
          have = true;
        } else {
          for (auto it = common.begin(); it != common.end();) {
            auto jt = cur.find(it->first);
            if (jt == cur.end() || jt->second <= 0) {
              it = common.erase(it);
            } else {
              it->second = std::min(it->second, jt->second);
              ++it;
            }
          }
        }
        if (common.empty())
          break;
      }
      std::set<Z> already_factors;
      for (const auto &f : s.factors)
        already_factors.insert(f.q);
      std::vector<std::pair<uint64_t, unsigned>> usable_common;
      std::vector<Z> odd_powers;
      uint64_t pow2_e = 0;
      for (auto [q, e] : common) {
        if (q < 2 || e <= 0 || e > 33554432)
          continue;
        Z zq(q);
        if (already_factors.count(zq) || !prime64(zq))
          continue;
        usable_common.push_back({q, static_cast<unsigned>(e)});
        if (q == 2)
          pow2_e = static_cast<uint64_t>(e);
        else
          odd_powers.push_back(powz(zq, static_cast<unsigned>(e)));
      }
      if (!usable_common.empty()) {
        Z G = balanced_product(odd_powers, 0, odd_powers.size());
        if (pow2_e > 0)
          G <<= static_cast<unsigned>(pow2_e);
        if (G > 1 && G <= s.remainder) {
          Z quo, rem;
          fast_divmod(s.remainder, G, quo, rem);
          if (rem == 0) {
            s.remainder = std::move(quo);
            extracted_common_factor = true;
            for (auto [q, e_base] : usable_common) {
              unsigned e_tot = e_base;
              Z zq(q);
              if (q == 2) {
                if (s.remainder > 1 && (s.remainder & 1) == 0) {
                  unsigned extra = boost::multiprecision::lsb(s.remainder);
                  s.remainder >>= extra;
                  e_tot += extra;
                }
              } else if (s.remainder >= zq &&
                         fast_bigmul::mod_u64_abs(s.remainder, q) == 0ull) {
                // Strip any residual valuation of q from the sum (typically 1-2 extra powers!)
                std::vector<std::pair<Z, unsigned>> powers;
                Z block = zq;
                unsigned step = 1;
                Z rq, rr;
                while (block <= s.remainder) {
                  fast_divmod(s.remainder, block, rq, rr);
                  if (rr != 0)
                    break;
                  s.remainder = std::move(rq);
                  e_tot += step;
                  powers.push_back({block, step});
                  if (bits(block) * 2 - 1 > bits(s.remainder))
                    break;
                  block = fast_sqr(block);
                  step *= 2;
                }
                for (auto it = powers.rbegin(); it != powers.rend(); ++it) {
                  if (it->first <= s.remainder) {
                    fast_divmod(s.remainder, it->first, rq, rr);
                    if (rr == 0) {
                      s.remainder = std::move(rq);
                      e_tot += it->second;
                    }
                  }
                }
              }
              s.factors.push_back({zq, e_tot, true, {}, false, false});
              if (q == 2)
                s.F <<= e_tot;
              else
                s.F = fast_mul(s.F, powz(zq, e_tot));
            }
          }
        }
      }
    }
  }
  if (source && !extracted_common_factor)
    collect(source, candidates);

  // Ultra-fast batched zero-copy limb-scan trial division by all primes <= 10000!
  if (s.remainder > 1 && (s.remainder & 1) == 0) {
    remove(Z(2));
  }
  const auto &ps = small_primes();
  for (const auto &batch : small_prime_batches()) {
    if (s.remainder == 1)
      break;
    if (!budget())
      break;
    const uint64_t rem_b = fast_bigmul::mod_u64_abs(s.remainder, batch.prod);
    if (rem_b == 0ull) {
      for (uint16_t idx = batch.begin; idx < batch.end && s.remainder > 1 && budget(); ++idx)
        remove(Z(ps[idx]));
    } else {
      const uint64_t g = fast_bigmul::gcd_u64(rem_b, batch.prod);
      if (g > 1ull) {
        for (uint16_t idx = batch.begin; idx < batch.end && s.remainder > 1 && budget(); ++idx) {
          if (g % ps[idx] == 0ull)
            remove(Z(ps[idx]));
        }
      }
    }
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Tree &a, const Tree &b) { return a->v < b->v; });
  for (auto &c : candidates) {
    if (s.remainder == 1)
      break;
    if (!budget())
      break;
    Z q = c->v;
    if (q > 0)
      q >>= boost::multiprecision::lsb(q);
    for (const auto &batch : small_prime_batches()) {
      if (q <= 1 || !budget())
        break;
      const uint64_t rem_b = fast_bigmul::mod_u64_abs(q, batch.prod);
      const uint64_t g = (rem_b == 0ull) ? batch.prod : fast_bigmul::gcd_u64(rem_b, batch.prod);
      if (g > 1ull) {
        for (uint16_t idx = batch.begin; idx < batch.end && q > 1 && budget(); ++idx) {
          if (g % ps[idx] == 0ull) {
            Z qp, qr;
            while (q > 1 && fast_bigmul::mod_u64_abs(q, ps[idx]) == 0ull) {
              fast_divmod(q, Z(ps[idx]), qp, qr);
              q = std::move(qp);
              if (!budget())
                break;
            }
          }
        }
      }
    }
    if (q > 1 && budget())
      remove(q, q == c->v ? c : Tree{});
  }

  if (s.remainder > 1 && bits(s.remainder) <= 65536 && budget()) {
    Z root = sqrt(s.remainder);
    if (fast_sqr(root) == s.remainder)
      remove(root);
  }
  if (s.remainder > 1 && bits(s.remainder) <= 64 && prime64(s.remainder)) {
    Z r = s.remainder;
    remove(r);
  }
  s.complete = (s.F == s.value);
  s.sufficient = sign == -1 ? fast_bigmul::sq_gt(s.F, t->v)
                            : fast_bigmul::sq_gt(s.F - 1, t->v);
  update_side_cubic(s, t->v, sign);
  return s;
}

struct Plan {
  Side minus, plus;
  std::string choice;
};

inline bool bls_combined_sufficient(const Z &F1, const Z &F2, const Z &n) {
  if (F1 <= 1 || F2 <= 1)
    return false;
  // gcd(N-1, N+1) divides 2, so gcd(F1, F2) is 1 or 2!
  const bool both_even = ((F1 & 1) == 0) && ((F2 & 1) == 0);
  const uint64_t b1 = bits(F1), b2 = bits(F2), bn = bits(n);
  // M = F1 * F2 / (both_even ? 2 : 1)
  const uint64_t bm_lo = b1 + b2 - 2u - (both_even ? 1u : 0u);
  const uint64_t bm_hi = b1 + b2 - (both_even ? 1u : 0u);
  if (2ull * bm_hi < bn)
    return false;
  if (2ull * bm_lo >= bn)
    return true;
  Z M = both_even ? fast_mul(F1 >> 1, F2) : fast_mul(F1, F2);
  return fast_bigmul::sq_gt(M, n);
}

inline Plan analyze(const Tree &t, const std::vector<Tree> &hints = {},
                    const std::vector<Helper> &helpers = {}, bool trust = false,
                    unsigned budget_ms = 2000, bool prove_helpers = false,
                    bool need_both_sides = true,
                    bool allow_proth_shortcut = true) {
  Plan p;
  if (t->v < 3 || (t->v & 1) == 0) {
    if (need_both_sides) {
      p.minus = analyze_side(t, -1, hints, helpers, trust, budget_ms);
      p.plus = analyze_side(t, 1, hints, helpers, trust, budget_ms);
    }
    p.choice = "trial";
    return p;
  }
  Z nm1 = t->v - 1;
  unsigned s = boost::multiprecision::lsb(nm1);
  Z k = nm1 >> s;
  const bool is_proth = (bits(k) <= s);
  if (is_proth && !need_both_sides && allow_proth_shortcut) {
    p.choice = "proth";
    return p;
  }
  p.minus = analyze_side(t, -1, hints, helpers, trust, budget_ms);
  if (!need_both_sides && !is_proth) {
    if (p.minus.sufficient && p.minus.factors.size() <= 3) {
      p.choice = "pocklington";
      return p;
    }
    if (!p.minus.sufficient && p.minus.cubic_sufficient &&
        p.minus.cubic_factors_needed <= 3) {
      p.choice = "bls5";
      return p;
    }
  }
  p.plus = analyze_side(t, 1, hints, helpers, trust, budget_ms);
  if (is_proth)
    p.choice = "proth";
  else if (p.minus.sufficient && p.plus.sufficient)
    p.choice = p.minus.factors.size() <= 3 * p.plus.factors.size()
                   ? "pocklington"
                   : "morrison";
  else if (p.minus.sufficient)
    p.choice = "pocklington";
  else if (p.plus.sufficient)
    p.choice = "morrison";
  else if (p.minus.cubic_sufficient && p.plus.cubic_sufficient)
    p.choice = p.minus.cubic_factors_needed <= 3 * p.plus.cubic_factors_needed
                   ? "bls5"
                   : "bls19";
  else if (p.minus.cubic_sufficient)
    p.choice = "bls5";
  else if (p.plus.cubic_sufficient)
    p.choice = "bls19";
  else if (bls_combined_sufficient(p.minus.F, p.plus.F, t->v))
    p.choice = "bls";
  else {
    p.choice = "mr";
    for (auto &f : p.minus.factors)
      if (!f.proven && (!f.helper || prove_helpers) && f.structure &&
          f.q < t->v) {
        Z F = fast_mul(p.minus.F, powz(f.q, f.exponent));
        if (fast_bigmul::sq_gt(F, t->v)) {
          p.choice = "recursive-pocklington";
          break;
        }
      }
    if (p.choice == "mr")
      for (auto &f : p.plus.factors)
        if (!f.proven && (!f.helper || prove_helpers) && f.structure &&
            f.q < t->v) {
          Z F = fast_mul(p.plus.F, powz(f.q, f.exponent));
          if (fast_bigmul::sq_gt(F - 1, t->v)) {
            p.choice = "recursive-morrison";
            break;
          }
        }
    if (p.choice == "mr")
      for (size_t i = 0; i < p.minus.factors.size(); ++i) {
        auto &f = p.minus.factors[i];
        if (!f.proven && (!f.helper || prove_helpers) && f.structure &&
            f.q < t->v) {
          Side tmp = p.minus;
          tmp.factors[i].proven = true;
          tmp.F = fast_mul(tmp.F, powz(f.q, f.exponent));
          if (select_bls5_subset(tmp, t->v).eval.bound_ok) {
            p.choice = "recursive-bls5";
            break;
          }
        }
      }
    if (p.choice == "mr")
      for (size_t i = 0; i < p.plus.factors.size(); ++i) {
        auto &f = p.plus.factors[i];
        if (!f.proven && (!f.helper || prove_helpers) && f.structure &&
            f.q < t->v) {
          Side tmp = p.plus;
          tmp.factors[i].proven = true;
          tmp.F = fast_mul(tmp.F, powz(f.q, f.exponent));
          if (select_bls19_subset(tmp, t->v).eval.bound_ok) {
            p.choice = "recursive-bls19";
            break;
          }
        }
      }
  }
  return p;
}

inline Side proof_subset(const Side &s, const Z &n, int sign) {
  Side r = s;
  r.F = 1;
  r.factors.clear();
  std::vector<Factor> v = s.factors;
  std::sort(v.begin(), v.end(), [](const Factor &a, const Factor &b) {
    return factor_weight_bits(a) > factor_weight_bits(b);
  });
  for (auto &f : v)
    if (f.proven || f.assumed) {
      r.factors.push_back(f);
      if (f.q == 2)
        r.F <<= f.exponent;
      else
        r.F = fast_mul(r.F, powz(f.q, f.exponent));
      if (sign == -1 ? fast_bigmul::sq_gt(r.F, n)
                     : fast_bigmul::sq_gt(r.F - 1, n))
        break;
    }
  return r;
}

} // namespace cpprove

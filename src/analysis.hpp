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
};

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
  if (source)
    collect(source, candidates);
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
      return s;
    }
  }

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
                    bool need_both_sides = true) {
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
  if (is_proth && !need_both_sides) {
    p.choice = "proth";
    return p;
  }
  p.minus = analyze_side(t, -1, hints, helpers, trust, budget_ms);
  if (!need_both_sides && p.minus.sufficient && !is_proth) {
    // Only bother analyzing N+1 if N-1 has many factors (> 3) where Morrison could be cheaper
    if (p.minus.factors.size() <= 3) {
      p.choice = "pocklington";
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

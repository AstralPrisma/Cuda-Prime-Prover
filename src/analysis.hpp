// SPDX-License-Identifier: MIT
#pragma once
#include "expression.hpp"
#include <chrono>
#include <map>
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
      x = x * x % n;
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
inline Z powz(Z b, unsigned e) {
  Z v = 1;
  while (e) {
    if (e & 1)
      v *= b;
    e >>= 1;
    if (e)
      b *= b;
  }
  return v;
}
inline std::pair<Z, unsigned> strip_structural(const Tree &t, const Z &q) {
  if (t->v == q)
    return {Z(1), 1};
  if (t->op == "*") {
    auto a = strip_structural(t->args[0], q),
         b = strip_structural(t->args[1], q);
    return {a.first * b.first, a.second + b.second};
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
    } else
      while (rest % q == 0) {
        rest /= q;
        ++e;
      }
    if (e)
      return {rest, e};
  }
  return {t->v, 0};
}
inline const std::vector<unsigned> &small_primes() {
  static auto ps = []() {
    std::vector<bool> c(10001);
    std::vector<unsigned> p;
    for (unsigned i = 2; i <= 10000; ++i)
      if (!c[i]) {
        p.push_back(i);
        if (i * i <= 10000)
          for (unsigned j = i * i; j <= 10000; j += i)
            c[j] = true;
      }
    return p;
  }();
  return ps;
}
using SmallFactorMap = std::map<uint64_t, int64_t>;
// Factor the small operands before expanding their powers. Returning true means
// every factor is a deterministically proven uint64 prime. The caller still
// reconstructs and compares the entire product against the expanded N +/- 1.
inline bool factor_structure(const Tree &t, SmallFactorMap &out) {
  if (t->v == 0)
    return false;
  Z value = t->v < 0 ? -t->v : t->v;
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
    std::vector<bool> composite(n + 1);
    for (unsigned q = 2; q <= n; ++q)
      if (!composite[q]) {
        if (uint64_t(q) * q <= n)
          for (unsigned j = q * q; j <= n; j += q)
            composite[j] = true;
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
  return balanced_product(values, begin, middle) *
         balanced_product(values, middle, end);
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
    std::vector<bool> composite(cap + 1);
    for (unsigned p = 2; p <= cap; ++p)
      if (!composite[p]) {
        out.push_back(std::make_shared<Node>(Node{Z(p), "", {}}));
        if (uint64_t(p) * p <= cap)
          for (unsigned j = p * p; j <= cap; j += p)
            composite[j] = true;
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
  // Peel the outer +/- 1; validate every candidate against the expanded
  // integer.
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
    if (q < 2 || q > s.remainder || s.remainder % q != 0)
      return;
    unsigned e = 0;
    if (q == 2) {
      e = boost::multiprecision::lsb(s.remainder);
      s.remainder >>= e;
    } else {
      std::vector<std::pair<Z, unsigned>> powers;
      Z block = q;
      unsigned step = 1;
      while (block <= s.remainder && s.remainder % block == 0) {
        s.remainder /= block;
        e += step;
        powers.push_back({block, step});
        if (!budget())
          break;
        if (bits(block) * 2 - 1 > bits(s.remainder))
          break;
        block *= block;
        step *= 2;
      }
      for (auto it = powers.rbegin(); it != powers.rend() && budget(); ++it)
        if (it->first <= s.remainder && s.remainder % it->first == 0) {
          s.remainder /= it->first;
          e += it->second;
        }
    }
    bool known = bits(q) <= 64 && prime64(q);
    bool assumed = helper && trust && !known;
    s.factors.push_back({q, e, known, tree, assumed, helper});
    if (known || assumed) {
      if (q == 2)
        s.F <<= e;
      else
        s.F *= powz(q, e);
    }
  };
  // Helpers are exact, signed inputs, independent of the bounded discovery
  // budget.
  for (auto &h : helpers)
    if (h.sign == sign) {
      auto &q = h.tree->v;
      if (q < 2)
        throw std::runtime_error("helper must be >=2");
      if (bits(q) <= 64 && !prime64(q))
        throw std::runtime_error(
            "helper is composite (uint64 deterministic test)");
      Tree source;
      if (sign == -1 && t->op == "+") {
        if (t->args[1]->v == 1)
          source = t->args[0];
        else if (t->args[0]->v == 1)
          source = t->args[1];
      }
      if (sign == 1 && t->op == "-" && t->args[1]->v == 1)
        source = t->args[0];
      bool structural = false;
      if (source && s.remainder == s.value) {
        auto part = strip_structural(source, q);
        if (part.second) {
          Z power = powz(q, part.second);
          if (power * part.first != s.value)
            throw std::runtime_error("structural helper product mismatch");
          s.remainder = part.first;
          unsigned e = part.second;
          while (s.remainder >= q && s.remainder % q == 0) {
            s.remainder /= q;
            ++e;
            power *= q;
          }
          bool known = bits(q) <= 64 && prime64(q);
          s.factors.push_back({q, e, known, h.tree, trust && !known, true});
          if (known || trust)
            s.F *= power;
          structural = true;
        }
      }
      if (!structural) {
        if (s.value % q != 0)
          throw std::runtime_error(std::string("helper does not divide N") +
                                   (sign == 1 ? "+1" : "-1"));
        remove(q, h.tree, true);
      }
    }
  if (source) {
    SmallFactorMap known;
    if (factor_structure(source, known)) {
      std::vector<Z> powers;
      for (auto [q, e] : known) {
        if (e < 0 || e > 4194304)
          throw std::runtime_error("invalid structural factor exponent");
        if (e)
          powers.push_back(powz(Z(q), static_cast<unsigned>(e)));
      }
      if (balanced_product(powers, 0, powers.size()) != s.value)
        throw std::runtime_error(
            "structural factor product differs from N +/- 1");
      s.factors.clear();
      for (auto [q, e] : known)
        if (e)
          s.factors.push_back({Z(q), static_cast<unsigned>(e), true, {}});
      s.F = s.value;
      s.remainder = 1;
      s.complete = true;
      s.sufficient =
          sign == -1 ? s.F * s.F > t->v : (s.F - 1) * (s.F - 1) > t->v;
      return s;
    }
  }
  for (unsigned p : small_primes()) {
    if (s.remainder == 1)
      break;
    if (!budget())
      break;
    remove(Z(p));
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
    for (unsigned p : small_primes()) {
      if (!budget())
        break;
      if (p != 2)
        while (q > 1 && q % p == 0) {
          q /= p;
          if (!budget())
            break;
        }
    }
    if (q > 1 && budget())
      remove(q, q == c->v ? c : Tree{});
  }
  // Never apply expensive generic root/factoring searches to huge unknown
  // cofactors.
  if (s.remainder > 1 && bits(s.remainder) <= 65536 && budget()) {
    Z root = sqrt(s.remainder);
    if (root * root == s.remainder)
      remove(root);
  }
  if (s.remainder > 1 && bits(s.remainder) <= 64 && prime64(s.remainder)) {
    Z r = s.remainder;
    remove(r);
  }
  s.complete = s.F == s.value;
  s.sufficient = sign == -1 ? s.F * s.F > t->v : (s.F - 1) * (s.F - 1) > t->v;
  return s;
}
struct Plan {
  Side minus, plus;
  std::string choice;
};
inline Plan analyze(const Tree &t, const std::vector<Tree> &hints = {},
                    const std::vector<Helper> &helpers = {}, bool trust = false,
                    unsigned budget_ms = 2000, bool prove_helpers = false) {
  Plan p;
  p.minus = analyze_side(t, -1, hints, helpers, trust, budget_ms);
  p.plus = analyze_side(t, 1, hints, helpers, trust, budget_ms);
  if (t->v < 3 || (t->v & 1) == 0) {
    p.choice = "trial";
    return p;
  }
  Z nm1 = t->v - 1;
  unsigned s = boost::multiprecision::lsb(nm1);
  Z k = nm1 >> s;
  if (k < (Z(1) << s))
    p.choice = "proth";
  else if (p.minus.sufficient && p.plus.sufficient)
    p.choice = p.minus.factors.size() <= 3 * p.plus.factors.size()
                   ? "pocklington"
                   : "morrison";
  else if (p.minus.sufficient)
    p.choice = "pocklington";
  else if (p.plus.sufficient)
    p.choice = "morrison";
  else {
    p.choice = "mr";
    for (auto &f : p.minus.factors)
      if (!f.proven && (!f.helper || prove_helpers) && f.structure &&
          f.q < t->v) {
        Z F = p.minus.F;
        F *= powz(f.q, f.exponent);
        if (F * F > t->v) {
          p.choice = "recursive-pocklington";
          break;
        }
      }
    if (p.choice == "mr")
      for (auto &f : p.plus.factors)
        if (!f.proven && (!f.helper || prove_helpers) && f.structure &&
            f.q < t->v) {
          Z F = p.plus.F;
          F *= powz(f.q, f.exponent);
          if ((F - 1) * (F - 1) > t->v) {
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
    return uint64_t(bits(a.q)) * a.exponent > uint64_t(bits(b.q)) * b.exponent;
  });
  for (auto &f : v)
    if (f.proven || f.assumed) {
      r.factors.push_back(f);
      if (f.q == 2)
        r.F <<= f.exponent;
      else
        r.F *= powz(f.q, f.exponent);
      if (sign == -1 ? r.F * r.F > n : (r.F - 1) * (r.F - 1) > n)
        break;
    }
  return r;
}
} // namespace cpprove

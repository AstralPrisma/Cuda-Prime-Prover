// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <cctype>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace cpprove {
using Z = boost::multiprecision::cpp_int;
// A line-ending backslash (or a Markdown-escaped pair) joins physical lines.
// Unescaped whitespace never concatenates distinct numeric tokens.
inline std::string continuations(const std::string &input) {
  if (input.size() > 1048576)
    throw std::runtime_error("expression exceeds 1 MiB");
  std::string out;
  for (size_t i = 0; i < input.size();) {
    if (input[i] != '\\') {
      out += input[i++];
      continue;
    }
    size_t j = i;
    while (j < input.size() && input[j] == '\\')
      ++j;
    if (j - i > 2)
      throw std::runtime_error(
          "at most two backslashes in a line continuation");
    while (j < input.size() && (input[j] == ' ' || input[j] == '\t'))
      ++j;
    if (j < input.size() && input[j] == '\r')
      ++j;
    if (j == input.size() || input[j] != '\n')
      throw std::runtime_error(
          "backslash is only allowed at a physical line ending");
    ++j;
    while (j < input.size() && (input[j] == ' ' || input[j] == '\t'))
      ++j;
    if (j == input.size())
      throw std::runtime_error("dangling line continuation");
    i = j;
  }
  return out;
}
inline unsigned bits(const Z &x) {
  return x == 0 ? 0 : boost::multiprecision::msb(x < 0 ? -x : x) + 1;
}
inline Z gcd(Z a, Z b) {
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  return boost::multiprecision::gcd(a, b);
}
inline Z mod(Z a, const Z &n) {
  a %= n;
  if (a < 0)
    a += n;
  return a;
}
namespace detail_ntt {
inline uint32_t pow_mod(uint32_t a, uint64_t e, uint32_t p) {
  uint64_t r = 1, x = a % p;
  while (e) {
    if (e & 1) r = (r * x) % p;
    x = (x * x) % p;
    e >>= 1;
  }
  return static_cast<uint32_t>(r);
}
inline void ntt(std::vector<uint32_t> &a, bool inv, uint32_t p, uint32_t g) {
  const size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    uint32_t wlen = pow_mod(g, (p - 1ull) / len, p);
    if (inv) wlen = pow_mod(wlen, p - 2ull, p);
    const size_t half = len >> 1;
    std::vector<uint32_t> ws(half);
    uint64_t cur = 1;
    for (size_t j = 0; j < half; ++j) {
      ws[j] = static_cast<uint32_t>(cur);
      cur = (cur * wlen) % p;
    }
    for (size_t i = 0; i < n; i += len) {
      for (size_t j = 0; j < half; ++j) {
        uint32_t u = a[i + j];
        uint32_t v = static_cast<uint32_t>((static_cast<uint64_t>(a[i + j + half]) * ws[j]) % p);
        uint32_t s = u + v;
        if (s >= p) s -= p;
        uint32_t d = (u >= v) ? (u - v) : (u + p - v);
        a[i + j] = s;
        a[i + j + half] = d;
      }
    }
  }
  if (inv) {
    const uint32_t inv_n = pow_mod(static_cast<uint32_t>(n), p - 2ull, p);
    for (uint32_t &x : a) x = static_cast<uint32_t>((static_cast<uint64_t>(x) * inv_n) % p);
  }
}
} // namespace detail_ntt

inline Z fast_mul(const Z &a, const Z &b) {
  if (a == 0 || b == 0) return 0;
  const unsigned ba = bits(a), bb = bits(b);
  if (ba < 4096 || bb < 4096) return a * b;
  const bool neg = (a < 0) ^ (b < 0);
  const bool sq = (&a == &b);
  std::vector<uint16_t> la, lb;
  export_bits(a < 0 ? Z(-a) : a, std::back_inserter(la), 16, false);
  if (!sq) export_bits(b < 0 ? Z(-b) : b, std::back_inserter(lb), 16, false);
  const size_t na = la.size(), nb = sq ? na : lb.size();
  if (std::min(na, nb) > 4000000) return a * b;
  size_t L = 1;
  while (L < na + nb) L <<= 1;
  if (L > (1u << 22)) return a * b;
  static constexpr uint32_t P0 = 880803841u, G0 = 26u;
  static constexpr uint32_t P1 = 943718401u, G1 = 7u;
  std::vector<uint32_t> a0(L, 0), a1(L, 0);
  for (size_t i = 0; i < na; ++i) a0[i] = a1[i] = la[i];
  detail_ntt::ntt(a0, false, P0, G0);
  detail_ntt::ntt(a1, false, P1, G1);
  if (sq) {
    for (size_t i = 0; i < L; ++i) {
      a0[i] = static_cast<uint32_t>((static_cast<uint64_t>(a0[i]) * a0[i]) % P0);
      a1[i] = static_cast<uint32_t>((static_cast<uint64_t>(a1[i]) * a1[i]) % P1);
    }
  } else {
    std::vector<uint32_t> b0(L, 0), b1(L, 0);
    for (size_t i = 0; i < nb; ++i) b0[i] = b1[i] = lb[i];
    detail_ntt::ntt(b0, false, P0, G0);
    detail_ntt::ntt(b1, false, P1, G1);
    for (size_t i = 0; i < L; ++i) {
      a0[i] = static_cast<uint32_t>((static_cast<uint64_t>(a0[i]) * b0[i]) % P0);
      a1[i] = static_cast<uint32_t>((static_cast<uint64_t>(a1[i]) * b1[i]) % P1);
    }
  }
  detail_ntt::ntt(a0, true, P0, G0);
  detail_ntt::ntt(a1, true, P1, G1);
  const size_t out_n = na + nb;
  std::vector<uint16_t> out(out_n + 4, 0);
  uint64_t carry = 0;
  for (size_t i = 0; i < out_n; ++i) {
    const uint32_t x0 = a0[i], x1 = a1[i];
    const uint32_t diff = (x1 >= x0) ? (x1 - x0) : (x1 + P1 - x0);
    const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(diff) * 15ull) % P1);
    const uint64_t c = static_cast<uint64_t>(x0) + static_cast<uint64_t>(P0) * t;
    const uint64_t lo = (c & 0xFFFFull) + (carry & 0xFFFFull);
    out[i] = static_cast<uint16_t>(lo & 0xFFFFull);
    carry = (c >> 16) + (carry >> 16) + (lo >> 16);
  }
  size_t pos = out_n;
  while (carry != 0) {
    out[pos++] = static_cast<uint16_t>(carry & 0xFFFFull);
    carry >>= 16;
  }
  while (pos > 1 && out[pos - 1] == 0) --pos;
  Z r = 0;
  import_bits(r, out.begin(), out.begin() + static_cast<std::ptrdiff_t>(pos), 16, false);
  return neg ? -r : r;
}
struct Node {
  Z v;
  std::string op;
  std::vector<std::shared_ptr<Node>> args;
};
using Tree = std::shared_ptr<Node>;
class Parser {
  std::string s;
  size_t p = 0;
  unsigned depth = 0, limit;
  size_t nodes = 0;
  uint64_t stored_bits = 0;
  [[noreturn]] void fail(const std::string &m) {
    throw std::runtime_error("expression column " + std::to_string(p + 1) +
                             ": " + m);
  }
  void ws() {
    while (p < s.size() && std::isspace((unsigned char)s[p]))
      ++p;
  }
  bool eat(char c) {
    ws();
    if (p < s.size() && s[p] == c) {
      ++p;
      return true;
    }
    return false;
  }
  Tree make(Z v, std::string op = "", std::vector<Tree> a = {}) {
    if (bits(v) > limit)
      fail("integer exceeds --max-bits");
    if (++nodes > 100000)
      fail("too many nodes");
    stored_bits += bits(v);
    if (stored_bits > 512ULL * 1024 * 1024)
      fail("expression tree exceeds 64 MiB of integer data");
    return std::make_shared<Node>(Node{std::move(v), op, std::move(a)});
  }
  uint64_t small(const Z &z, uint64_t cap, const char *name) {
    if (z < 0 || z > cap)
      fail(std::string(name) + " out of range");
    return z.convert_to<uint64_t>();
  }
  Z mul(const Z &a, const Z &b) {
    if (a != 0 && b != 0 && uint64_t(bits(a)) + bits(b) > uint64_t(limit) + 1)
      fail("product exceeds --max-bits");
    Z r = fast_mul(a, b);
    if (bits(r) > limit)
      fail("product exceeds --max-bits");
    return r;
  }
  Z power(Z a, const Z &ez) {
    uint64_t e = small(ez, UINT32_MAX, "exponent");
    Z r = 1;
    while (e) {
      if (e & 1)
        r = mul(r, a);
      e >>= 1;
      if (e)
        a = mul(a, a);
    }
    return r;
  }
  Tree sum() {
    auto a = product();
    for (;;) {
      if (eat('+')) {
        auto b = product();
        a = make(a->v + b->v, "+", {a, b});
      } else if (eat('-')) {
        auto b = product();
        a = make(a->v - b->v, "-", {a, b});
      } else
        return a;
    }
  }
  Tree product() {
    auto a = unary();
    for (;;) {
      if (eat('*')) {
        auto b = unary();
        a = make(mul(a->v, b->v), "*", {a, b});
      } else if (eat('/')) {
        auto b = unary();
        if (b->v == 0)
          fail("division by zero");
        if (a->v % b->v != 0)
          fail("division must be exact");
        a = make(a->v / b->v, "/", {a, b});
      } else if (eat('%')) {
        auto b = unary();
        if (b->v <= 0)
          fail("modulus must be positive");
        a = make(mod(a->v, b->v), "%", {a, b});
      } else
        return a;
    }
  }
  Tree unary() {
    if (++depth > 512)
      fail("nesting exceeds 512");
    Tree a;
    if (eat('+'))
      a = unary();
    else if (eat('-')) {
      auto b = unary();
      a = make(-b->v, "neg", {b});
    } else
      a = exponent();
    --depth;
    return a;
  }
  Tree exponent() {
    auto a = postfix();
    if (eat('^')) {
      auto b = unary();
      a = make(power(a->v, b->v), "^", {a, b});
    }
    return a;
  }
  Tree postfix() {
    auto a = atom();
    for (;;) {
      char kind = 0;
      if (eat('!'))
        kind = '!';
      else if (eat('#'))
        kind = '#';
      else
        return a;
      auto n = small(a->v, 1000000, "factorial/primorial argument");
      std::vector<unsigned> factors;
      std::vector<bool> composite;
      if (kind == '#')
        composite.resize(n + 1);
      for (unsigned i = 2; i <= n; ++i) {
        if (kind == '#' && composite[i])
          continue;
        factors.push_back(i);
        if (kind == '#' && uint64_t(i) * i <= n)
          for (unsigned j = i * i; j <= n; j += i)
            composite[j] = true;
      }
      std::function<Z(size_t, size_t)> prod = [&](size_t l, size_t r) -> Z {
        if (l == r)
          return 1;
        if (r - l == 1)
          return factors[l];
        size_t m = (l + r) / 2;
        return mul(prod(l, m), prod(m, r));
      };
      a = make(prod(0, factors.size()), std::string(1, kind), {a});
    }
  }
  Tree atom() {
    ws();
    if (eat('(')) {
      auto a = sum();
      if (!eat(')'))
        fail("expected ')'");
      return a;
    }
    if (p < s.size() && std::isdigit((unsigned char)s[p])) {
      Z v = 0;
      unsigned base = 10;
      if (p + 1 < s.size() && s[p] == '0' &&
          (s[p + 1] == 'x' || s[p + 1] == 'X')) {
        base = 16;
        p += 2;
      }
      size_t start = p;
      while (p < s.size()) {
        char c = s[p];
        unsigned d = c >= '0' && c <= '9'   ? c - '0'
                     : c >= 'a' && c <= 'f' ? c - 'a' + 10
                     : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                            : 99;
        if (d >= base) break;
        ++p;
      }
      if (start == p) fail("empty integer literal");
      const size_t nd = p - start;
      if (base == 16) {
        if ((nd - 1) * 4 >= limit) fail("literal exceeds --max-bits");
        for (size_t i = start; i < p; ++i) {
          char c = s[i];
          unsigned d = c >= '0' && c <= '9' ? c - '0' : (c >= 'a' ? c - 'a' + 10 : c - 'A' + 10);
          v = (v << 4) | d;
        }
      } else {
        // O(D log^2 D) divide-and-conquer decimal parser using fast_mul!
        auto pow10 = [&](size_t e) -> Z {
          Z res = 1, b = 10;
          while (e) {
            if (e & 1) res = fast_mul(res, b);
            e >>= 1;
            if (e) b = fast_mul(b, b);
          }
          return res;
        };
        std::function<Z(size_t, size_t)> parse_dec = [&](size_t lo, size_t hi) -> Z {
          if (hi - lo <= 18) {
            uint64_t val = 0;
            for (size_t i = lo; i < hi; ++i) val = val * 10ull + static_cast<uint64_t>(s[i] - '0');
            return Z(val);
          }
          size_t mid = lo + (hi - lo) / 2;
          Z left = parse_dec(lo, mid);
          Z right = parse_dec(mid, hi);
          Z p10 = pow10(hi - mid);
          return fast_mul(left, p10) + right;
        };
        v = parse_dec(start, p);
      }
      if (bits(v) > limit) fail("literal exceeds --max-bits");
      return make(v);
    }
    if (p < s.size() && std::isalpha((unsigned char)s[p])) {
      size_t start = p;
      while (p < s.size() && std::isalpha((unsigned char)s[p]))
        ++p;
      std::string name = s.substr(start, p - start);
      if (!eat('('))
        fail("expected function arguments");
      std::vector<Tree> a;
      a.push_back(sum());
      while (eat(','))
        a.push_back(sum());
      if (!eat(')'))
        fail("expected ')'");
      Z v;
      if (name == "abs" && a.size() == 1)
        v = a[0]->v < 0 ? -a[0]->v : a[0]->v;
      else if (name == "gcd" && a.size() == 2)
        v = gcd(a[0]->v, a[1]->v);
      else if (name == "lcm" && a.size() == 2) {
        Z g = gcd(a[0]->v, a[1]->v);
        v = g == 0 ? Z(0) : mul(a[0]->v / g, a[1]->v);
        if (v < 0)
          v = -v;
      } else if (name == "pow" && a.size() == 2)
        v = power(a[0]->v, a[1]->v);
      else
        fail("unknown function or wrong arity");
      return make(v, name, a);
    }
    fail("expected integer, function or '('");
  }

public:
  Parser(std::string input, unsigned maxbits = 4194304)
      : s(continuations(input)), limit(maxbits) {
    if (s.size() >= 3 && (unsigned char)s[0] == 239 &&
        (unsigned char)s[1] == 187 && (unsigned char)s[2] == 191)
      s.erase(0, 3);
  }
  Tree parse() {
    auto a = sum();
    ws();
    if (p != s.size())
      fail("unexpected trailing character");
    return a;
  }
};
} // namespace cpprove

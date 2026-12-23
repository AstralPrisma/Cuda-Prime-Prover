// SPDX-License-Identifier: MIT
#pragma once
#include "fast_bigmul.hpp"
#include <algorithm>
#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpprove {
using Z = boost::multiprecision::cpp_int;

// A line-ending backslash (or a Markdown-escaped pair) joins physical lines.
// Unescaped whitespace never concatenates distinct numeric tokens.
inline std::string continuations(const std::string &input, size_t max_bytes = 16777216) {
  if (input.size() > max_bytes)
    throw std::runtime_error("expression exceeds size limit");
  std::string out;
  out.reserve(input.size());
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
  return fast_bigmul::bit_len(x);
}

inline Z gcd(const Z &a, const Z &b) {
  return fast_bigmul::fast_gcd(a, b);
}

inline Z mod(const Z &a, const Z &n) {
  if (a >= 0 && a < n)
    return a;
  if (a < 0 && -a < n)
    return a + n;
  Z q, r;
  fast_bigmul::divmod(a, n, q, r);
  if (r < 0)
    r += n;
  return r;
}

inline Z fast_mul(const Z &a, const Z &b) {
  return fast_bigmul::mul_or_sqr(a, b, &a == &b);
}

inline Z fast_sqr(const Z &a) {
  return fast_bigmul::sqr(a);
}

inline void fast_divmod(const Z &a, const Z &b, Z &q, Z &r) {
  fast_bigmul::divmod(a, b, q, r);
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
  uint64_t max_stored_bits = 512ULL * 1024 * 1024;
  std::map<size_t, Z> pow10_cache;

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
    if (stored_bits > max_stored_bits)
      fail("expression tree exceeds integer data budget");
    return std::make_shared<Node>(Node{std::move(v), std::move(op), std::move(a)});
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
  Z power(const Z &a, const Z &ez) {
    uint64_t e = small(ez, UINT32_MAX, "exponent");
    if (e == 0)
      return 1;
    if (a == 0)
      return 0;
    if (a == 1)
      return 1;
    if (a == -1)
      return (e & 1) ? Z(-1) : Z(1);
    const uint64_t ab = bits(a);
    // Conservative lower-bound check before expanding huge powers:
    // |a| >= 2^(ab-1) => bits(|a|^e) >= (ab - 1) * e + 1
    if (ab > 1 && (ab - 1) * e >= uint64_t(limit))
      fail("power exceeds --max-bits");
    if (a == 2) {
      if (e >= uint64_t(limit))
        fail("power exceeds --max-bits");
      return Z(1) << static_cast<unsigned>(e);
    }
    const bool neg = (a < 0);
    Z base = neg ? Z(-a) : a;
    unsigned tz = boost::multiprecision::lsb(base);
    if (tz > 0) {
      if (uint64_t(tz) * e >= uint64_t(limit))
        fail("power exceeds --max-bits");
      base >>= tz;
    }
    Z r = 1;
    if (base > 1) {
      unsigned top = 63;
      while (top > 0 && ((e >> top) & 1ull) == 0)
        --top;
      r = base;
      for (int i = static_cast<int>(top) - 1; i >= 0; --i) {
        r = mul(r, r);
        if (((e >> i) & 1ull) != 0ull)
          r = mul(r, base);
      }
    }
    if (tz > 0) {
      if (bits(r) + uint64_t(tz) * e > uint64_t(limit))
        fail("power exceeds --max-bits");
      r <<= static_cast<unsigned>(tz * e);
    }
    if (bits(r) > limit)
      fail("power exceeds --max-bits");
    return (neg && (e & 1ull)) ? Z(-r) : r;
  }
  const Z &get_pow10(size_t e) {
    auto it = pow10_cache.find(e);
    if (it != pow10_cache.end())
      return it->second;
    if (e == 0)
      return pow10_cache.emplace(0, Z(1)).first->second;
    if (e <= 18) {
      uint64_t v = 1;
      for (size_t i = 0; i < e; ++i)
        v *= 10ull;
      return pow10_cache.emplace(e, Z(v)).first->second;
    }
    const size_t half = e >> 1;
    const Z &h = get_pow10(half);
    Z res = fast_sqr(h);
    if (e & 1u)
      res *= 10u;
    return pow10_cache.emplace(e, std::move(res)).first->second;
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
        Z q, rem;
        fast_divmod(a->v, b->v, q, rem);
        if (rem != 0)
          fail("division must be exact");
        a = make(std::move(q), "/", {a, b});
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
      uint64_t v2 = 0;
      std::vector<uint64_t> chunks;
      chunks.reserve(static_cast<size_t>(n / 3 + 4));
      uint64_t cur = 1;
      auto push_factor = [&](unsigned f) {
        if (f == 0) return;
        unsigned tz = 0;
        while ((f & 1u) == 0u) { f >>= 1; ++tz; }
        v2 += tz;
        if (f <= 1u) return;
        if (cur > UINT64_MAX / f) {
          chunks.push_back(cur);
          cur = f;
        } else {
          cur *= f;
        }
      };
      if (kind == '#') {
        std::vector<uint8_t> composite(static_cast<size_t>(n) + 1u, 0);
        for (unsigned i = 2; i <= n; ++i) {
          if (composite[i])
            continue;
          push_factor(i);
          if (uint64_t(i) * i <= n)
            for (unsigned j = i * i; j <= n; j += i)
              composite[j] = 1;
        }
      } else {
        for (unsigned i = 2; i <= n; ++i)
          push_factor(i);
      }
      if (cur > 1)
        chunks.push_back(cur);
      std::function<Z(size_t, size_t)> prod = [&](size_t l, size_t r) -> Z {
        if (l == r)
          return 1;
        if (r - l == 1)
          return Z(chunks[l]);
        size_t m = (l + r) / 2;
        return mul(prod(l, m), prod(m, r));
      };
      Z val = prod(0, chunks.size());
      if (v2 > 0) {
        if (bits(val) + v2 > uint64_t(limit))
          fail("product exceeds --max-bits");
        val <<= static_cast<unsigned>(v2);
      }
      a = make(std::move(val), std::string(1, kind), {a});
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
        if (d >= base)
          break;
        ++p;
      }
      if (start == p)
        fail("empty integer literal");
      // Trim leading zeros so O(D) bit checks are exact even for 0x0000...
      size_t nz = start;
      while (nz < p && s[nz] == '0')
        ++nz;
      if (nz == p) {
        return make(Z(0));
      }
      const size_t nd = p - nz;
      if (base == 16) {
        auto hexval = [](char c) -> uint8_t {
          return static_cast<uint8_t>(c >= '0' && c <= '9' ? c - '0'
                                                           : (c >= 'a' ? c - 'a' + 10 : c - 'A' + 10));
        };
        const uint8_t top_nib = hexval(s[nz]);
        unsigned top_bits = (top_nib >= 8) ? 4 : (top_nib >= 4) ? 3 : (top_nib >= 2) ? 2 : 1;
        if ((nd - 1) * 4 + top_bits > limit)
          fail("literal exceeds --max-bits");
        // O(D) direct byte-packing + import_bits (MSB first)!
        std::vector<uint8_t> bytes;
        bytes.reserve((nd + 1) / 2);
        size_t i = nz;
        if (nd & 1u) {
          bytes.push_back(hexval(s[i++]));
        }
        for (; i < p; i += 2) {
          bytes.push_back(static_cast<uint8_t>((hexval(s[i]) << 4) | hexval(s[i + 1])));
        }
        import_bits(v, bytes.begin(), bytes.end(), 8, true);
      } else {
        // Quick lower-bound bit check: 10^(nd-1) > 2^(limit) if (nd-1)*3.321928 > limit + 1
        if (nd > 1 && static_cast<double>(nd - 1) * 3.321928094887362 > static_cast<double>(limit) + 2.0)
          fail("literal exceeds --max-bits");
        // Memoized O(D log^2 D) divide-and-conquer decimal parser using fast_mul!
        std::function<Z(size_t, size_t)> parse_dec = [&](size_t lo, size_t hi) -> Z {
          if (hi - lo <= 18) {
            uint64_t val = 0;
            for (size_t i = lo; i < hi; ++i)
              val = val * 10ull + static_cast<uint64_t>(s[i] - '0');
            return Z(val);
          }
          size_t mid = lo + (hi - lo) / 2;
          Z left = parse_dec(lo, mid);
          Z right = parse_dec(mid, hi);
          const Z &p10 = get_pow10(hi - mid);
          return fast_mul(left, p10) + right;
        };
        v = parse_dec(nz, p);
      }
      if (bits(v) > limit)
        fail("literal exceeds --max-bits");
      return make(std::move(v));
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
        v = a[0]->v < 0 ? Z(-a[0]->v) : a[0]->v;
      else if (name == "gcd" && a.size() == 2)
        v = gcd(a[0]->v, a[1]->v);
      else if (name == "lcm" && a.size() == 2) {
        Z g = gcd(a[0]->v, a[1]->v);
        if (g == 0) {
          v = 0;
        } else {
          Z q, rem;
          fast_divmod(a[0]->v, g, q, rem);
          v = mul(q, a[1]->v);
        }
        if (v < 0)
          v = -v;
      } else if (name == "pow" && a.size() == 2)
        v = power(a[0]->v, a[1]->v);
      else
        fail("unknown function or wrong arity");
      return make(std::move(v), std::move(name), std::move(a));
    }
    fail("expected integer, function or '('");
  }

public:
  Parser(std::string input, unsigned maxbits = 4194304)
      : s(continuations(input, std::max<size_t>(16777216u, static_cast<size_t>(maxbits) / 2u + 1048576u))),
        limit(maxbits),
        max_stored_bits(std::max<uint64_t>(512ULL * 1024 * 1024, static_cast<uint64_t>(maxbits) * 128ull)) {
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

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
  while (b != 0) {
    Z t = a % b;
    a = b;
    b = t;
  }
  return a < 0 ? -a : a;
}
inline Z mod(Z a, const Z &n) {
  a %= n;
  if (a < 0)
    a += n;
  return a;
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
    Z r = a * b;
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
        if (d >= base)
          break;
        v *= base;
        v += d;
        ++p;
        if (bits(v) > limit)
          fail("literal exceeds --max-bits");
      }
      if (start == p)
        fail("empty integer literal");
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

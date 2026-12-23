// SPDX-License-Identifier: MIT
#pragma once
#include "expression.hpp"
#include <functional>
#include <vector>

namespace cpprove {
using Progress = std::function<void(unsigned, unsigned)>;
struct LucasPairResult {
  Z u, v, q;
};
struct LucasVResult {
  Z v0, v1, q;
};
class CudaMod {
  struct Impl;
  std::unique_ptr<Impl> p;

public:
  explicit CudaMod(const Z &n, int device = 0);
  ~CudaMod();
  Z multiply(const Z &a, const Z &b);
  Z power(const Z &a, const Z &e, Progress progress = {});
  LucasPairResult lucas_pair_power(const Z &baseU, const Z &baseV,
                                   const Z &baseQ, const Z &index,
                                   const Z &D, Progress progress = {});
  // Pure 2.0-mont/bit V-ladder (1.0-mont/bit on trailing zeros when !need_v1 and baseQ == +-1).
  // Returns {V_index(baseV, baseQ), V_{index+1}(baseV, baseQ) [if need_v1], baseQ^index} mod N.
  LucasVResult lucas_v_power(const Z &baseV, const Z &baseQ, const Z &index,
                             bool need_v1 = true, Progress progress = {});
  // GPU-resident Miller-Rabin squaring chain: checks x^(2^r) mod N for r = 1..s-1.
  // Returns 1 if -1 mod N hit (passes MR), 0 if 1 hit or exhausted (composite), -1 if stopped.
  int mr_square_chain(const Z &x, unsigned s,
                      const std::function<bool()> &check_stop = {});
  // GPU-resident batch modular product of vals[l..h-1] mod N (1 decode, zero intermediate PCIe!).
  Z batch_mul_mod(const std::vector<Z> &vals, size_t l, size_t h);
  Z squares(const Z &a, unsigned count);
  double last_square_milliseconds() const;
  unsigned length() const;
};
std::string device_name(int device);
} // namespace cpprove

// SPDX-License-Identifier: MIT
#pragma once
#include "expression.hpp"
#include <functional>
namespace cpprove {
using Progress = std::function<void(unsigned, unsigned)>;
class CudaMod {
  struct Impl;
  std::unique_ptr<Impl> p;

public:
  explicit CudaMod(const Z &n, int device = 0);
  ~CudaMod();
  Z multiply(const Z &a, const Z &b);
  Z power(const Z &a, const Z &e, Progress progress = {});
  Z squares(const Z &a, unsigned count);
  double last_square_milliseconds() const;
  unsigned length() const;
};
std::string device_name(int device);
} // namespace cpprove

// SPDX-License-Identifier: MIT
#include "analysis.hpp"
#include "backend.hpp"
#include "result_output.hpp"
#include <chrono>
#include <csignal>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
namespace cp = cpprove;
using cp::Z;
using Clock = std::chrono::steady_clock;
static volatile std::sig_atomic_t stopped = 0;
static void signal_stop(int) { stopped = 1; }
static double seconds(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
static std::string hex(const Z &n) {
  if (n == 0)
    return "0";
  std::vector<uint8_t> bytes;
  export_bits(n < 0 ? Z(-n) : n, std::back_inserter(bytes), 8, true);
  static constexpr char lut[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2 + (n < 0 ? 1 : 0));
  if (n < 0)
    out.push_back('-');
  bool started = false;
  for (uint8_t b : bytes) {
    if (!started) {
      if (b == 0)
        continue;
      if (b >> 4)
        out.push_back(lut[b >> 4]);
      out.push_back(lut[b & 0xFu]);
      started = true;
    } else {
      out.push_back(lut[b >> 4]);
      out.push_back(lut[b & 0xFu]);
    }
  }
  return started ? out : "0";
}
static std::string json(const std::string &s) {
  std::string r = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      r += '\\';
      r += c;
    } else if (c == '\n')
      r += "\\n";
    else if (c == '\r')
      r += "\\r";
    else if (c == '\t')
      r += "\\t";
    else if (c < 32)
      r += '?';
    else
      r += c;
  }
  return r + '"';
}
struct Options {
  std::string expr, file, batch, backend = "cuda", mode = "auto", factorfile;
  unsigned budget_ms = 2000;
  unsigned maxbits = 4194304, iterations = 20;
  int device = 0;
  bool eval = false, print = false, verify = false, bench = false, self = false,
       quiet = false, rawpow = false, plan = false, trust = false,
       prove_helpers = false;
  std::string base, exponent;
  std::string log_file = "logs/CudaPrimeProver.log", output_cert;
  bool json_output = false;
  unsigned progress_interval = 5;
  Clock::time_point started = Clock::now();
  ResultOutput *output = nullptr;
  std::vector<uint64_t> bases = {2, 3, 5};
  std::vector<cp::Tree> hints;
  std::vector<cp::Helper> helpers;
};
static unsigned number(const std::string &s, unsigned max = UINT32_MAX) {
  size_t end = 0;
  auto x = std::stoull(s, &end);
  if (s.empty() || s[0] == '-' || end != s.size() || x > max)
    throw std::runtime_error("invalid numeric option: " + s);
  return unsigned(x);
}
struct Engine {
  const Z &n;
  const Options &o;
  std::unique_ptr<cp::CudaMod> gpu;
  Clock::time_point last = Clock::now();
  unsigned power_phase = 0;
  Engine(const Z &n, const Options &o) : n(n), o(o) {
    if (o.backend == "cuda")
      gpu.reset(new cp::CudaMod(n, o.device));
  }
  Z multiply(const Z &a, const Z &b) {
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    Z r = gpu ? gpu->multiply(a, b) : cp::mod(a * b, n);
    if (gpu && o.verify && r != cp::mod(a * b, n))
      throw std::runtime_error("CPU multiply MISMATCH");
    return r;
  }
  Z power(const Z &a, const Z &e,
          const std::string &label = "modular exponentiation") {
    ++power_phase;
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    auto start = Clock::now();
    Z r;
    if (gpu)
      r = gpu->power(a, e, [&](unsigned done, unsigned total) {
        if (stopped)
          throw std::runtime_error("interrupted; no result claimed");
        if (!o.quiet && seconds(last) >= o.progress_interval) {
          double elapsed = seconds(start);
          std::cerr << "phase " << power_phase << " [" << label << "] progress "
                    << done << '/' << total << " bits, " << std::fixed
                    << std::setprecision(1) << 100.0 * done / total
                    << "%, elapsed " << seconds(o.started) << " s, stage ETA "
                    << (total - done) * elapsed / done << " s\n";
          last = Clock::now();
        }
      });
    else
      r = boost::multiprecision::powm(cp::mod(a, n), e, n);
    if (o.verify && gpu) {
      Z ref = boost::multiprecision::powm(cp::mod(a, n), e, n);
      if (r != ref)
        throw std::runtime_error("CPU verification MISMATCH; result invalid");
    }
    return r;
  }
};
static int jacobi(Z a, Z n) {
  a = cp::mod(a, n);
  int s = 1;
  while (a != 0) {
    while ((a & 1) == 0) {
      a >>= 1;
      unsigned r = (n & 7).convert_to<unsigned>();
      if (r == 3 || r == 5)
        s = -s;
    }
    std::swap(a, n);
    if ((a & 3) == 3 && (n & 3) == 3)
      s = -s;
    a %= n;
  }
  return n == 1 ? s : 0;
}
struct Result {
  std::string status, method;
  std::vector<std::string> evidence;
};
struct LucasPair {
  Z u, v, q;
};
static LucasPair lucas_pair_power(Engine &e, const LucasPair &base,
                                  const Z &index, const Z &D,
                                  const std::string &label) {
  if (e.gpu) {
    auto stage_start = Clock::now();
    auto r = e.gpu->lucas_pair_power(
        base.u, base.v, base.q, index, D,
        [&](unsigned done, unsigned total) {
          if (stopped)
            throw std::runtime_error("interrupted; no result claimed");
          if (!e.o.quiet && seconds(e.last) >= e.o.progress_interval) {
            std::cerr << "Lucas progress " << done << '/' << total
                      << " bits, elapsed " << seconds(e.o.started)
                      << " s, stage ETA "
                      << (total - done) * seconds(stage_start) / done
                      << " s [" << label << "]\n";
            e.last = Clock::now();
          }
        });
    if (e.o.verify) {
      Options cpu_options = e.o;
      cpu_options.backend = "cpu";
      cpu_options.quiet = true;
      Engine cpu_engine(e.n, cpu_options);
      LucasPair ref = lucas_pair_power(cpu_engine, base, index, D, label);
      if (r.u != ref.u || r.v != ref.v || r.q != ref.q)
        throw std::runtime_error("CPU Lucas pair MISMATCH; result invalid");
    }
    return {r.u, r.v, r.q};
  }
  if (index <= 0)
    throw std::runtime_error("Lucas index must be positive");
  auto half = [&](const Z &x) -> Z {
    Z y = cp::mod(x, e.n);
    if ((y & 1) != 0)
      y += e.n;
    return Z(y >> 1);
  };
  auto add = [&](const LucasPair &a, const LucasPair &b) {
    return LucasPair{
        half(e.multiply(a.u, b.v) + e.multiply(b.u, a.v)),
        half(e.multiply(a.v, b.v) +
             e.multiply(D, e.multiply(a.u, b.u))),
        e.multiply(a.q, b.q)};
  };
  auto twice = [&](const LucasPair &a) {
    return LucasPair{e.multiply(a.u, a.v),
                     cp::mod(e.multiply(a.v, a.v) - 2 * a.q, e.n),
                     e.multiply(a.q, a.q)};
  };
  LucasPair result{0, 2, 1};
  unsigned total = cp::bits(index);
  auto start = Clock::now();
  for (unsigned j = total; j > 0; --j) {
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    result = twice(result);
    if (boost::multiprecision::bit_test(index, j - 1))
      result = add(result, base);
    if (!e.o.quiet && seconds(e.last) >= e.o.progress_interval) {
      unsigned done = total - j + 1;
      std::cerr << "Lucas progress " << done << '/' << total
                << " bits, elapsed " << seconds(e.o.started)
                << " s, stage ETA " << (total - done) * seconds(start) / done
                << " s [" << label << "]\n";
      e.last = Clock::now();
    }
  }
  return result;
}
static Z lucasU(Engine &e, const Z &index, int P, int Q) {
  Z U = 0, V = 2, Qk = 1, D = Z(P) * P - 4 * Q;
  auto half = [&](Z x) {
    x = cp::mod(x, e.n);
    if ((x & 1) != 0)
      x += e.n;
    return Z(x >> 1);
  };
  auto start = Clock::now();
  unsigned total = cp::bits(index);
  for (unsigned j = total; j > 0; --j) {
    U = e.multiply(U, V);
    V = cp::mod(e.multiply(V, V) - 2 * Qk, e.n);
    Qk = e.multiply(Qk, Qk);
    if (boost::multiprecision::bit_test(index, j - 1)) {
      Z u = half(P * U + V), v = half(D * U + P * V);
      U = u;
      V = v;
      Qk = cp::mod(Qk * Q, e.n);
    }
    if (!e.o.quiet && seconds(e.last) >= e.o.progress_interval) {
      unsigned done = total - j + 1;
      std::cerr << "Lucas progress " << done << '/' << total
                << " bits, elapsed " << seconds(e.o.started) << " s, stage ETA "
                << (total - done) * seconds(start) / done << " s\n";
      e.last = Clock::now();
    }
  }
  return U;
}
static LucasPair lucas_index_one(int P, int Q) { return LucasPair{1, P, Q}; }

// Exact batch coprimality check using GPU modular product + binary-split fallback.
// Mathematically identical to testing gcd(vals[j], N) for every j, but takes 1 GCD instead of k!
static bool batch_check_coprime(Engine &e, const std::vector<Z> &vals,
                                std::vector<bool> &is_unit, Z &nontrivial_factor) {
  const size_t k = vals.size();
  is_unit.assign(k, false);
  std::vector<size_t> nz;
  nz.reserve(k);
  for (size_t j = 0; j < k; ++j) {
    if (vals[j] != 0)
      nz.push_back(j);
  }
  if (nz.empty())
    return true;
  std::function<bool(size_t, size_t)> solve = [&](size_t l, size_t h) -> bool {
    Z prod = vals[nz[l]];
    for (size_t i = l + 1; i < h; ++i)
      prod = e.multiply(prod, vals[nz[i]]);
    Z g = cp::gcd(prod, e.n);
    if (g == 1) {
      for (size_t i = l; i < h; ++i)
        is_unit[nz[i]] = true;
      return true;
    }
    if (g > 1 && g < e.n) {
      nontrivial_factor = g;
      return false;
    }
    if (h - l == 1) {
      // vals[nz[l]] == 0 mod N (degenerate residue, not coprime)
      return true;
    }
    size_t mid = l + (h - l) / 2;
    return solve(l, mid) && solve(mid, h);
  };
  return solve(0, nz.size());
}

static Result pocklington(Engine &e, const cp::Side &s) {
  Result r{"UNPROVEN", "Pocklington N-1 (shared exponent tree)", {}};
  if (s.F * s.F <= e.n) {
    r.evidence.push_back("insufficient usable factorization: F^2 <= N");
    return r;
  }
  std::vector<cp::Factor> pending;
  const auto selected = cp::proof_subset(s, e.n, -1);
  for (const auto &f : selected.factors)
    if (f.proven || f.assumed)
      pending.push_back(f);
  Z certified = 1;
  bool conditional = false;
  // Prefer quadratic nonresidues even when q=2 is not in the selected subset.
  // Keep the remaining bases as a fallback: odd-q proofs do not require this
  // preference, and a candidate may have no nonresidue in the bounded range.
  std::set<unsigned> known_divisors;
  for (const auto &f : s.factors)
    if (f.proven && f.q <= 2000000)
      known_divisors.insert(f.q.convert_to<unsigned>());
  std::vector<unsigned> proving_bases, fallback;
  std::vector<bool> composite(2000001);
  auto search_start = Clock::now();
  for (unsigned base = 2; base <= 2000000 && proving_bases.size() < 64;
       ++base) {
    if (composite[base])
      continue;
    if (uint64_t(base) * base <= 2000000)
      for (unsigned multiple = base * base; multiple <= 2000000;
           multiple += base)
        composite[multiple] = true;
    if (fallback.size() < 64)
      fallback.push_back(base);
    // If p divides N-1 and N=1 mod 4, reciprocity gives (p/N)=1.
    // This cheaply skips all the already-known small primes of N!/K+1.
    if (base != 2 && (e.n & 3) == 1 && known_divisors.count(base))
      continue;
    if (seconds(search_start) > 2.0)
      break;
    if (jacobi(base, e.n) == -1)
      proving_bases.push_back(base);
  }
  for (unsigned base : fallback)
    if (std::find(proving_bases.begin(), proving_bases.end(), base) ==
        proving_bases.end())
      proving_bases.push_back(base);
  unsigned tested_rounds = 0;
  for (unsigned base : proving_bases) {
    if (pending.empty())
      break;
    bool needs2 = false;
    for (const auto &f : pending)
      if (f.q == 2)
        needs2 = true;
    if (needs2 && jacobi(base, e.n) != -1) {
      if (!e.o.quiet)
        std::cerr << "skip base=" << base << ": Jacobi != -1 for pending q=2\n";
      continue;
    }
    if (tested_rounds++ >= 64)
      break;
    if (!e.o.quiet)
      std::cerr << "Pocklington base=" << base
                << ", pending factors=" << pending.size()
                << ", certified bits=" << cp::bits(certified)
                << "; shared exponent tree\n";
    std::vector<Z> products(4 * pending.size()), leaves(pending.size());
    std::function<void(size_t, size_t, size_t)> build = [&](size_t i, size_t l,
                                                            size_t h) {
      if (h - l == 1) {
        products[i] = pending[l].q;
        return;
      }
      size_t m = (l + h) / 2;
      build(2 * i, l, m);
      build(2 * i + 1, m, h);
      products[i] = cp::fast_mul(products[2 * i], products[2 * i + 1]);
    };
    build(1, 0, pending.size());
    Z nm1 = e.n - 1;
    if (nm1 % products[1] != 0)
      throw std::runtime_error("proof factor product does not divide N-1");
    Z root = e.power(base, nm1 / products[1], "Pocklington root");
    std::function<void(size_t, size_t, size_t, const Z &)> descend =
        [&](size_t i, size_t l, size_t h, const Z &x) {
          if (h - l == 1) {
            leaves[l] = x;
            return;
          }
          size_t m = (l + h) / 2;
          Z next = e.power(x, products[2 * i + 1], "Pocklington branch");
          descend(2 * i, l, m, next);
          next = e.power(x, products[2 * i], "Pocklington branch");
          descend(2 * i + 1, m, h, next);
        };
    descend(1, 0, pending.size(), root);
    // A leaf x=a^((N-1)/q) also supplies the full Fermat check x^q.
    size_t cheapest = 0;
    for (size_t j = 1; j < pending.size(); ++j)
      if (pending[j].q < pending[cheapest].q)
        cheapest = j;
    if (leaves[cheapest] != 1 && e.power(leaves[cheapest], pending[cheapest].q,
                                         "Pocklington Fermat check") != 1) {
      r.status = "COMPOSITE";
      r.evidence.push_back("Fermat witness=" + std::to_string(base));
      return r;
    }
    std::vector<Z> diffs(pending.size());
    for (size_t j = 0; j < pending.size(); ++j)
      diffs[j] = leaves[j] == 0 ? (e.n - 1) : (leaves[j] - 1);
    std::vector<bool> ok_unit;
    Z bad_factor = 0;
    if (!batch_check_coprime(e, diffs, ok_unit, bad_factor)) {
      r.status = "COMPOSITE";
      r.evidence.push_back("nontrivial gcd");
      return r;
    }
    std::vector<cp::Factor> retry;
    for (size_t j = 0; j < pending.size(); ++j) {
      if (!ok_unit[j]) {
        retry.push_back(pending[j]);
        if (!e.o.quiet)
          std::cerr << "retry q_bits=" << cp::bits(pending[j].q)
                    << ": residue=1; current base gives no certificate for "
                       "this factor\n";
        continue;
      }
      certified = cp::fast_mul(certified, cp::powz(pending[j].q, pending[j].exponent));
      conditional |= pending[j].assumed;
      r.evidence.push_back("q=0x" + hex(pending[j].q) +
                           " exponent=" + std::to_string(pending[j].exponent) +
                           " a=" + std::to_string(base));
      if (cp::fast_mul(certified, certified) > e.n) {
        r.status = conditional ? "PRIME_ASSUMING_HELPERS" : "PRIME";
        return r;
      }
    }
    pending = std::move(retry);
  }
  return r;
}
static Result morrison(Engine &e, const cp::Side &s) {
  Result r{"UNPROVEN", "Morrison N+1 (shared Lucas tree)", {}};
  if ((s.F - 1) * (s.F - 1) <= e.n) {
    r.evidence.push_back("insufficient proven factorization: (F-1)^2 <= N");
    return r;
  }
  // Include a factor reserve: certify any successful subset from this one
  // sequence, rather than rerunning the large root when a small q fails.
  // Select minimal proven factor subset with F > sqrt(N) plus a modest 64-bit reserve
  // (avoids 2x factor bloat from F^4 > N^3 AND eliminates O(B^2) Boost squaring inside the loop!)
  const uint64_t need_bits = (static_cast<uint64_t>(cp::bits(e.n)) + 1) / 2 + 64;
  cp::Side selected = s;
  selected.F = 1;
  selected.factors.clear();
  auto candidates = s.factors;
  std::sort(candidates.begin(), candidates.end(), [](const cp::Factor &a,
                                                    const cp::Factor &b) {
    return uint64_t(cp::bits(a.q)) * a.exponent >
           uint64_t(cp::bits(b.q)) * b.exponent;
  });
  uint64_t acc_bits = 0;
  for (const auto &f : candidates)
    if (f.proven || f.assumed) {
      selected.factors.push_back(f);
      Z qpow = cp::powz(f.q, f.exponent);
      selected.F = cp::fast_mul(selected.F, qpow);
      acc_bits = cp::bits(selected.F);
      if (acc_bits >= need_bits) {
        Z fm1 = selected.F - 1;
        if (cp::fast_mul(fm1, fm1) > e.n) break;
      }
    }
  std::vector<cp::Factor> pending;
  for (const auto &f : selected.factors)
    if (f.proven || f.assumed)
      pending.push_back(f);
  if (pending.empty())
    return r;
  bool needs2 = false;
  for (const auto &f : pending)
    needs2 |= f.q == 2;
  unsigned tested_rounds = 0;
  auto search_start = Clock::now();
  for (int attempt = 0; attempt < 1000000; ++attempt) {
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    if (tested_rounds >= 64 || seconds(search_start) > 10.0)
      break;
    int P, Q;
    Z D;
    if ((e.n & 3) == 3) {
      P = attempt + 1;
      Q = -1;
      D = Z(P) * P + 4;
    } else if (!needs2 && attempt < 1000) {
      P = attempt + 3;
      Q = 1;
      D = Z(P) * P - 4;
    } else {
      int k = (!needs2) ? (attempt - 1000) : attempt;
      P = 1;
      int d = (5 + 2 * k) * (k % 2 ? -1 : 1);
      Q = (1 - d) / 4;
      D = d;
    }
    Z g = cp::gcd(Z(2) * Q * D, e.n);
    if (g > 1 && g < e.n) {
      r.status = "COMPOSITE";
      r.evidence.push_back("nontrivial discriminant gcd");
      return r;
    }
    if (g != 1 || (needs2 && jacobi(Z(Q), e.n) != -1) ||
        jacobi(D, e.n) != -1)
      continue;
    ++tested_rounds;
    if (!e.o.quiet)
      std::cerr << "Morrison round=" << tested_rounds << " P=" << P
                << " Q=" << Q << " D=" << D
                << ", selected factors=" << pending.size()
                << "; shared Lucas tree\n";
    auto proof_start = Clock::now();

    // Build a product tree over the distinct selected prime divisors.  A
    // Lucas pair at index (N+1)/product(root) can be lifted down the tree:
    // multiplying an index by the sibling product reaches each leaf index
    // (N+1)/q.  This replaces one full Lucas exponentiation per q.
    std::vector<Z> products(4 * pending.size());
    std::vector<LucasPair> leaves(pending.size());
    std::function<void(size_t, size_t, size_t)> build =
        [&](size_t i, size_t l, size_t h) {
          if (h - l == 1) {
            products[i] = pending[l].q;
            return;
          }
          size_t m = (l + h) / 2;
          build(2 * i, l, m);
          build(2 * i + 1, m, h);
          products[i] = cp::fast_mul(products[2 * i], products[2 * i + 1]);
        };
    build(1, 0, pending.size());
    Z np1 = e.n + 1;
    if (np1 % products[1] != 0)
      throw std::runtime_error("proof factor product does not divide N+1");

    LucasPair one = lucas_index_one(P, Q);
    LucasPair root = lucas_pair_power(
        e, one, np1 / products[1], D, "Morrison root");

    std::function<void(size_t, size_t, size_t, const LucasPair &)> descend =
        [&](size_t i, size_t l, size_t h, const LucasPair &x) {
          if (h - l == 1) {
            leaves[l] = x;
            return;
          }
          size_t m = (l + h) / 2;
          LucasPair next = lucas_pair_power(
              e, x, products[2 * i + 1], D, "Morrison branch");
          descend(2 * i, l, m, next);
          next = lucas_pair_power(e, x, products[2 * i], D,
                                  "Morrison branch");
          descend(2 * i + 1, m, h, next);
        };
    descend(1, 0, pending.size(), root);
    size_t cheapest = 0;
    for (size_t j = 1; j < pending.size(); ++j)
      if (pending[j].q < pending[cheapest].q)
        cheapest = j;
    // A leaf is Pair((N+1)/q); lifting by q supplies the full
    // U_(N+1) condition without scanning a second full-size exponent.
    LucasPair full = lucas_pair_power(e, leaves[cheapest], pending[cheapest].q,
                                      D, "Morrison full check");
    if (full.u != 0) {
      r.status = "COMPOSITE";
      r.evidence.push_back("Lucas U_(N+1) != 0; P=" + std::to_string(P) +
                           " Q=" + std::to_string(Q));
      return r;
    }

    Z certified = 1;
    bool conditional = false;
    std::vector<cp::Factor> certified_factors;
    std::vector<Z> leaf_u(pending.size());
    for (size_t j = 0; j < pending.size(); ++j)
      leaf_u[j] = leaves[j].u;
    std::vector<bool> ok_unit;
    Z bad_factor = 0;
    if (!batch_check_coprime(e, leaf_u, ok_unit, bad_factor)) {
      r.status = "COMPOSITE";
      r.evidence.push_back("nontrivial Lucas gcd");
      return r;
    }
    for (size_t j = 0; j < pending.size(); ++j) {
      if (!ok_unit[j]) {
        if (!e.o.quiet)
          std::cerr << "unused q=0x" << hex(pending[j].q)
                    << ": Lucas residue=0 in current sequence\n";
        continue;
      }
      certified = cp::fast_mul(certified, cp::powz(pending[j].q, pending[j].exponent));
      certified_factors.push_back(pending[j]);
      if (cp::fast_mul(certified - 1, certified - 1) > e.n)
        break;
    }
    search_start += Clock::now() - proof_start;
    if ((certified - 1) * (certified - 1) > e.n) {
      r.status = "PRIME";
      for (const auto &f : certified_factors) {
        conditional |= f.assumed;
        r.evidence.push_back("q=0x" + hex(f.q) +
                             " exponent=" + std::to_string(f.exponent) +
                             " P=" + std::to_string(P) +
                             " Q=" + std::to_string(Q));
      }
      if (conditional)
        r.status = "PRIME_ASSUMING_HELPERS";
      r.evidence.push_back("U_(N+1)=0; certified same-sequence factor gcds=1; (F-1)^2>N; rounds=" + std::to_string(tested_rounds));
      return r;
    }
  }
  return r;
}
static bool mr(Engine &e, uint64_t base, std::vector<std::string> &ev) {
  Z a = base % e.n;
  if (a == 0)
    return true;
  Z d = e.n - 1;
  unsigned s = boost::multiprecision::lsb(d);
  d >>= s;
  Z x = e.power(a, d, "Miller-Rabin base " + std::to_string(base));
  ev.push_back("MR base=" + std::to_string(base) + " initial_residue_low64=0x" +
               hex(x & ((Z(1) << 64) - 1)));
  if (x == 1 || x == e.n - 1)
    return true;
  for (unsigned r = 1; r < s; ++r) {
    if (e.gpu)
      x = e.gpu->multiply(x, x);
    else
      x = (x * x) % e.n;
    if (x == e.n - 1)
      return true;
    if (x == 1)
      return false;
  }
  return false;
}
static Result test(const cp::Tree &t, const Options &o, unsigned depth = 0) {
  const Z &n = t->v;
  Result out;
  out.method = "trial division";
  if (n < 2) {
    out.status = "NOT_PRIME";
    return out;
  }
  for (unsigned p = 2; p <= 997; ++p) {
    bool prime = true;
    for (unsigned j = 2; j * j <= p; ++j)
      if (p % j == 0) {
        prime = false;
        break;
      }
    if (!prime)
      continue;
    if (n == p) {
      out.status = "PRIME";
      return out;
    }
    if (n % p == 0) {
      out.status = "COMPOSITE";
      out.evidence.push_back("factor=" + std::to_string(p));
      return out;
    }
  }
  Engine e(n, o);
  if (o.mode == "fermat") {
    out.method = "Fermat";
    for (auto base : o.bases) {
      Z a = base % n;
      if (a == 0)
        throw std::runtime_error("Fermat base must be nonzero modulo N");
      Z r = e.power(a, n - 1, "Fermat base " + std::to_string(base));
      out.evidence.push_back("base=" + std::to_string(base) +
                             " residue_low64=0x" + hex(r & ((Z(1) << 64) - 1)));
      if (r != 1) {
        out.status = "COMPOSITE";
        return out;
      }
    }
    out.status = "PRP";
    return out;
  }
  if (o.mode == "auto" || o.mode == "prove" || o.mode == "proth" ||
      o.mode == "pocklington" || o.mode == "morrison") {
    auto plan = cp::analyze(t, o.hints, o.helpers, o.trust, o.budget_ms,
                            o.prove_helpers);
    std::string selected =
        (o.mode == "auto" || o.mode == "prove") ? plan.choice : o.mode;
    if (!o.quiet)
      std::cerr << "selected " << selected
                << "; usable N-1 factor bits=" << cp::bits(plan.minus.F)
                << "; N+1 factor bits=" << cp::bits(plan.plus.F) << '\n';
    Z nm1 = n - 1;
    unsigned s = boost::multiprecision::lsb(nm1);
    Z k = nm1 >> s;
    if (selected == "proth") {
      if (k >= (Z(1) << s))
        return {"UNPROVEN", "Proth", {"N is not a Proth number"}};
      out.method = "Proth";
      for (unsigned a = 2; a < 256; ++a) {
        Z g = cp::gcd(Z(a), n);
        if (g > 1 && g < n) {
          out.status = "COMPOSITE";
          out.evidence.push_back("factor=" + hex(g));
          return out;
        }
        if (jacobi(a, n) != -1)
          continue;
        Z r = e.power(a, nm1 >> 1, "Proth base " + std::to_string(a));
        out.status = r == nm1 ? "PRIME" : "COMPOSITE";
        out.evidence.push_back("Proth witness a=" + std::to_string(a));
        return out;
      }
      if (o.mode == "proth")
        return {"UNPROVEN", "Proth", {"witness search exhausted"}};
    }
    auto prove_factors = [&](cp::Side &side) {
      if (depth >= 128)
        return;
      for (auto &f : side.factors)
        if (!f.proven && !f.assumed && (!f.helper || o.prove_helpers) &&
            f.structure && f.q < n) {
          Options sub = o;
          sub.mode = "prove";
          sub.helpers.clear();
          sub.hints.clear();
          auto proof = test(f.structure, sub, depth + 1);
          if (proof.status == "PRIME" ||
              proof.status == "PRIME_ASSUMING_HELPERS") {
            f.proven = proof.status == "PRIME";
            f.assumed = !f.proven;
            side.F *= cp::powz(f.q, f.exponent);
            out.evidence.insert(out.evidence.end(), proof.evidence.begin(),
                                proof.evidence.end());
          }
        }
    };
    if (selected == "pocklington" || selected == "recursive-pocklington") {
      prove_factors(plan.minus);
      auto r = pocklington(e, plan.minus);
      r.evidence.insert(r.evidence.begin(), out.evidence.begin(),
                        out.evidence.end());
      if (r.status != "UNPROVEN" || o.mode == "pocklington")
        return r;
    }
    if ((selected == "morrison" || selected == "recursive-morrison")) {
      prove_factors(plan.plus);
      auto r = morrison(e, plan.plus);
      r.evidence.insert(r.evidence.begin(), out.evidence.begin(),
                        out.evidence.end());
      if (r.status != "UNPROVEN" || o.mode == "morrison")
        return r;
    }
  }
  out.method = "strong Miller-Rabin";
  std::vector<uint64_t> bases = o.bases;
  if (cp::bits(n) <= 64)
    bases = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
  for (auto a : bases)
    if (!mr(e, a, out.evidence)) {
      out.status = "COMPOSITE";
      return out;
    }
  out.status = cp::bits(n) <= 64   ? "PRIME"
               : o.mode == "prove" ? "UNPROVEN"
                                   : "PRP";
  if (cp::bits(n) <= 64)
    out.method = "deterministic Miller-Rabin uint64";
  return out;
}
static void selftest(const Options &o) {
  unsigned checked = 0;
  auto require = [&](bool b, const char *m) {
    if (!b)
      throw std::runtime_error(std::string("SELFTEST FAILED: ") + m);
    ++checked;
  };
  std::vector<std::pair<std::string, Z>> valid = {
      {"2^3^2", 512},
      {"-2^2", -4},
      {"(-2)^2", 4},
      {"2*3+4", 10},
      {"10!/7!", 720},
      {"11#", 2310},
      {"gcd(48,18)+lcm(4,6)", 18},
      {"pow(3,4)", 81},
      {"-7%3", 2},
      {"0x10+1", 17},
      {"0^0", 1},
      {"((2*((2*1)^2+1))^2+1)", 101}};
  for (auto &v : valid)
    require(cp::Parser(v.first).parse()->v == v.second, "parser value");
  for (auto &s : {"2/3", "1/0", "2^(-1)", "2^^3", "(2+3", "2 3", "foo(1)", "0x",
                  "2**3", "5#x", "pow(2,3,4)", "1%-2"}) {
    bool bad = false;
    try {
      cp::Parser(s).parse();
    } catch (...) {
      bad = true;
    }
    require(bad, "malformed expression accepted");
  }
  std::mt19937_64 rng(0x4350503031);
  for (unsigned size :
       {3,   16,  17,  31,  32,  33,   63,   64,   65,    127,  128,
        129, 255, 256, 257, 521, 1024, 2048, 4096, 16384, 65536}) {
    Z n = Z(1) << (size - 1);
    for (unsigned i = 0; i < size; i += 64)
      n |= Z(rng()) << i;
    n &= (Z(1) << size) - 1;
    n |= 1;
    if (n < 3)
      n = 3;
    cp::CudaMod gpu(n, o.device);
    for (unsigned j = 0; j < 5; ++j) {
      Z a, b;
      if (j == 0) {
        a = n - 1;
        b = n - 1;
      } else if (j == 1) {
        a = 0;
        b = n - 1;
      } else if (j == 2) {
        a = 1;
        b = n - 1;
      } else {
        a = 0;
        b = 0;
        for (unsigned i = 0; i < size; i += 64) {
          a |= Z(rng()) << i;
          b |= Z(rng()) << i;
        }
        a %= n;
        b %= n;
      }
      require(gpu.multiply(a, b) == (a * b) % n, "CUDA modular multiplication");
    }
    Z a = rng();
    Z exp = 257;
    require(gpu.power(a, exp) == boost::multiprecision::powm(a, exp, n),
            "CUDA modular power");
    Z ref = cp::mod(a, n);
    for (unsigned i = 0; i < 9; ++i)
      ref = ref * ref % n;
    require(gpu.squares(a, 9) == ref, "CUDA repeated square");
    std::cerr << "selftest arithmetic bits=" << size << " OK\n";
  }
  Options opts = o;
  opts.verify = true;
  opts.mode = "mr";
  for (auto &s :
       {"1009", "10007", "65537", "2147483647", "18446744073709551557"})
    require(test(cp::Parser(s).parse(), opts).status == "PRIME",
            "prime misclassified");
  for (auto &s :
       {"1009*1013", "3215031751", "3825123056546413051", "341550071728321"})
    require(test(cp::Parser(s).parse(), opts).status == "COMPOSITE",
            "pseudoprime misclassified");
  opts.mode = "prove";
  require(test(cp::Parser("3*2^30+1").parse(), opts).status == "PRIME",
          "Proth proof");
  opts.mode = "pocklington";
  require(test(cp::Parser("2^31-1").parse(), opts).status == "PRIME",
          "Pocklington proof");
  opts.mode = "morrison";
  require(test(cp::Parser("2^31-1").parse(), opts).status == "PRIME",
          "Morrison proof");
  std::cout << "{\"self_test\":\"PASS\",\"checks\":" << checked << "}\n";
}
static void show_side(const cp::Side &s) {
  std::cout << "{\"value_bits\":" << cp::bits(s.value)
            << ",\"usable_factor_bits\":" << cp::bits(s.F)
            << ",\"budget_exhausted\":"
            << (s.budget_exhausted ? "true" : "false")
            << ",\"complete\":" << (s.complete ? "true" : "false")
            << ",\"sufficient\":" << (s.sufficient ? "true" : "false")
            << ",\"unfactored_bits\":" << cp::bits(s.remainder)
            << ",\"factors\":[";
  for (size_t i = 0; i < s.factors.size(); ++i) {
    auto &f = s.factors[i];
    if (i)
      std::cout << ',';
    std::cout << "{\"bits\":" << cp::bits(f.q) << ",\"exponent\":" << f.exponent
              << ",\"proven\":" << (f.proven ? "true" : "false")
              << ",\"assumed\":" << (f.assumed ? "true" : "false")
              << ",\"helper\":" << (f.helper ? "true" : "false")
              << ",\"has_structure\":" << (f.structure ? "true" : "false");
    if (cp::bits(f.q) <= 128)
      std::cout << ",\"value\":" << json(f.q.str());
    std::cout << '}';
  }
  std::cout << "]}";
}
static int run(const std::string &s, Options o) {
  auto start = Clock::now();
  o.started = start;
  auto t = cp::Parser(s, o.maxbits).parse();
  unsigned bit = cp::bits(t->v);
  double parsing = seconds(start);
  if (o.plan) {
    if (t->v < 2)
      throw std::runtime_error("analysis requires N>=2");
    auto p = cp::analyze(t, o.hints, o.helpers, o.trust, o.budget_ms,
                         o.prove_helpers);
    std::cout << "{\"selected\":" << json(p.choice) << ",\"minus\":";
    show_side(p.minus);
    std::cout << ",\"plus\":";
    show_side(p.plus);
    std::cout << ",\"analysis_seconds\":" << seconds(start) << "}\n";
    return 0;
  }
  if (o.eval) {
    unsigned digits = bit ? unsigned((bit - 1) * 0.3010299956639812) + 1 : 1;
    Z magnitude = t->v < 0 ? -t->v : t->v;
    Z boundary = cp::powz(10, digits);
    while (magnitude >= boundary) {
      boundary *= 10;
      ++digits;
    }
    while (digits > 1 && magnitude < boundary / 10) {
      boundary /= 10;
      --digits;
    }
    std::cout << "{\"bits\":" << bit << ",\"digits\":" << digits
              << ",\"parse_seconds\":" << parsing << ",\"low64_hex\":"
              << json(hex((t->v < 0 ? -t->v : t->v) & ((Z(1) << 64) - 1)));
    if (o.print)
      std::cout << ",\"value_hex\":"
                << json(t->v < 0 ? "-" + hex(-t->v) : hex(t->v));
    std::cout << "}\n";
    return 0;
  }
  if (t->v < 3 || (t->v & 1) == 0) {
    if (o.bench || o.rawpow)
      throw std::runtime_error("benchmark/pow requires an odd modulus >=3");
  }
  if (o.bench) {
    auto setup = Clock::now();
    Engine e(t->v, o);
    double setupTime = seconds(setup);
    Z x = t->v / 3;
    auto tm = Clock::now();
    if (e.gpu)
      x = e.gpu->squares(x, o.iterations);
    else
      for (unsigned i = 0; i < o.iterations; ++i)
        x = x * x % t->v;
    double elapsed = seconds(tm);
    if (o.verify && e.gpu) {
      Z ref = t->v / 3;
      for (unsigned i = 0; i < o.iterations; ++i)
        ref = ref * ref % t->v;
      if (x != ref)
        throw std::runtime_error("benchmark CPU MISMATCH");
    }
    std::cout << "{\"backend\":" << json(o.backend) << ",\"bits\":" << bit
              << ",\"iterations\":" << o.iterations
              << ",\"setup_seconds\":" << setupTime
              << ",\"elapsed_seconds\":" << elapsed
              << ",\"ms_per_square\":" << 1000 * elapsed / o.iterations
              << ",\"core_ms_per_square\":"
              << (e.gpu ? e.gpu->last_square_milliseconds() / o.iterations
                        : 1000 * elapsed / o.iterations)
              << ",\"cpu_verified\":" << (o.verify && e.gpu ? "true" : "false")
              << ",\"residue_hex\":" << json(hex(x)) << "}\n";
    return 0;
  }
  if (o.rawpow) {
    Engine e(t->v, o);
    auto a = cp::Parser(o.base, o.maxbits).parse()->v;
    auto exponent = cp::Parser(o.exponent, o.maxbits).parse()->v;
    if (exponent < 0)
      throw std::runtime_error("negative exponent");
    Z r = e.power(a, exponent);
    std::cout << "{\"residue_hex\":" << json(hex(r))
              << ",\"seconds\":" << seconds(start) << "}\n";
    return 0;
  }
  auto r = test(t, o);
  const double elapsed = seconds(start);
  std::ostringstream record;
  record << std::setprecision(12) << "{\"status\":" << json(r.status)
         << ",\"method\":" << json(r.method)
         << ",\"backend\":" << json(o.backend) << ",\"bits\":" << bit
         << ",\"seconds\":" << elapsed << ",\"evidence\":[";
  for (size_t i = 0; i < r.evidence.size(); ++i) {
    if (i)
      record << ',';
    record << json(r.evidence[i]);
  }
  record << "],\"expression\":" << json(s)
         << ",\"version\":\"0.1.6\",\"completed_unix_seconds\":"
         << std::time(nullptr) << '}';
  const std::string full = record.str();
  if (!o.output)
    throw std::runtime_error("result output was not initialized");
  o.output->save(full);
  if (o.json_output)
    std::cout << full << '\n';
  else {
    std::cout << r.status << " | " << bit << " bits | " << std::fixed
              << std::setprecision(3) << elapsed << " s | " << r.method << '\n'
              << "Log: " << o.output->log_path() << '\n';
    if (!o.output->cert_path().empty())
      std::cout << "Evidence: " << o.output->cert_path() << '\n';
  }

  return r.status == "COMPOSITE" || r.status == "NOT_PRIME" ? 1
         : r.status == "UNPROVEN"                           ? 3
                                                            : 0;
}
static void load_helpers(Options &o) {
  std::ifstream f(o.factorfile, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open factor file");
  std::string line;
  unsigned row = 0;
  size_t total = 0;
  while (std::getline(f, line)) {
    ++row;
    total += line.size();
    if (total > 4194304 || row > 4096)
      throw std::runtime_error("factor file limit: 4 MiB, 4096 lines");
    if (row == 1 && line.size() >= 3 && (unsigned char)line[0] == 239 &&
        (unsigned char)line[1] == 187 && (unsigned char)line[2] == 191)
      line.erase(0, 3);
    auto i = line.find_first_not_of(" \t\r");
    if (i == std::string::npos || line[i] == ';')
      continue;
    if ((line[i] != '+' && line[i] != '-') || i + 1 == line.size() ||
        !std::isspace((unsigned char)line[i + 1]))
      throw std::runtime_error("factor file line " + std::to_string(row) +
                               ": expected '+ EXPR' or '- EXPR'");
    try {
      o.helpers.push_back({line[i] == '+' ? 1 : -1,
                           cp::Parser(line.substr(i + 1), o.maxbits).parse()});
    } catch (const std::exception &e) {
      throw std::runtime_error("factor file line " + std::to_string(row) +
                               ": " + e.what());
    }
  }
}
int main(int argc, char **argv) {
  std::signal(SIGINT, signal_stop);
  std::signal(SIGTERM, signal_stop);
  try {
    Options o;
    auto arg = [&](int &i) {
      if (++i >= argc)
        throw std::runtime_error("missing option value");
      return std::string(argv[i]);
    };
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--expr")
        o.expr = arg(i);
      else if (a == "--file")
        o.file = arg(i);
      else if (a == "--batch")
        o.batch = arg(i);
      else if (a == "--backend")
        o.backend = arg(i);
      else if (a == "--mode" || a == "--algorithm")
        o.mode = arg(i);
      else if (a == "--plan")
        o.plan = true;
      else if (a == "--factors" || a == "--factor-file")
        o.factorfile = arg(i);
      else if (a == "--trust-helpers")
        o.trust = true;
      else if (a == "--prove-helpers")
        o.prove_helpers = true;
      else if (a == "--analysis-budget-ms")
        o.budget_ms = number(arg(i), 60000);
      else if (a == "--factor")
        o.hints.push_back(cp::Parser(arg(i)).parse());
      else if (a == "--device")
        o.device = number(arg(i), 64);
      else if (a == "--max-bits")
        o.maxbits = number(arg(i), 4194304);
      else if (a == "--iterations")
        o.iterations = number(arg(i), 10000000);
      else if (a == "--eval")
        o.eval = true;
      else if (a == "--print-value")
        o.print = true;
      else if (a == "--verify")
        o.verify = true;
      else if (a == "--benchmark")
        o.bench = true;
      else if (a == "--self-test")
        o.self = true;
      else if (a == "--quiet")
        o.quiet = true;
      else if (a == "--json")
        o.json_output = true;
      else if (a == "--log")
        o.log_file = arg(i);
      else if (a == "--output-cert")
        o.output_cert = arg(i);
      else if (a == "--progress-interval")
        o.progress_interval = number(arg(i), 3600);
      else if (a == "--pow") {
        o.rawpow = true;
        o.base = arg(i);
        o.exponent = arg(i);
      } else if (a == "--bases") {
        o.bases.clear();
        std::stringstream ss(arg(i));
        std::string v;
        while (std::getline(ss, v, ',')) {
          unsigned b = number(v);
          if (b < 2)
            throw std::runtime_error("bases must be >=2");
          o.bases.push_back(b);
        }
        if (o.bases.empty())
          throw std::runtime_error("empty bases");
      } else if (a == "--version") {
        std::cout << "CudaPrimeProver 0.1.6 (Dec 2026, exact NTT)\n";
        return 0;
      } else if (a == "--help" || a == "-h") {
        std::cout
            << "CudaPrimeProver 0.1.6 (Dec 2026)\n--expr EXPR | --file FILE | --batch "
               "FILE\n--backend cuda|cpu --device N --algorithm "
               "auto|mr|fermat|prove|proth|pocklington|morrison\n--plan "
               "--factor EXPR (repeatable)\n--factors FILE (+/- EXPR per line) "
               "--trust-helpers | --prove-helpers\n--analysis-budget-ms "
               "2000\n--log FILE --output-cert FILE "
               "--json\n--progress-interval SECONDS (default 5)\n--bases 2,3,5 "
               "--verify --quiet --max-bits "
               "4194304\n--eval [--print-value] | --pow BASE "
               "EXPONENT\n--benchmark --iterations N | --self-test\nOperators: "
               "+ - * / % ^ ! #; abs/gcd/lcm/pow. Division is exact.\n^ is "
               "right associative; -2^2=-4; n#=product of primes <=n.\nPRP is "
               "not a proof. Exit: 0 completed/pass, 1 composite/not prime,\n2 "
               "error/interrupted, 3 unproven. No checkpoint/resume in 0.1.\n"
               "Default: short summary; full result JSON appended to "
               "logs/CudaPrimeProver.log.\n"
               "--output-cert creates a new JSON/JSONL evidence file; existing "
               "files are preserved.\n"
               "--json prints the full result JSON to stdout. Elapsed is per "
               "candidate; ETA is per stage.\n";
        return 0;
      } else
        throw std::runtime_error("unknown option: " + a);
    }
    if (o.backend != "cuda" && o.backend != "cpu")
      throw std::runtime_error("backend must be cuda or cpu");
    if (o.mode != "auto" && o.mode != "mr" && o.mode != "fermat" &&
        o.mode != "prove" && o.mode != "proth" && o.mode != "pocklington" &&
        o.mode != "morrison")
      throw std::runtime_error("invalid mode");
    if (unsigned(o.eval) + unsigned(o.plan) + unsigned(o.bench) +
            unsigned(o.rawpow) + unsigned(o.self) >
        1)
      throw std::runtime_error("choose one operation");
    if (o.print && !o.eval)
      throw std::runtime_error("--print-value requires --eval");
    if (!o.maxbits || !o.iterations)
      throw std::runtime_error("limits must be positive");
    if (o.trust && o.prove_helpers)
      throw std::runtime_error("choose trust or prove helpers");
    bool testing = !(o.self || o.eval || o.plan || o.bench || o.rawpow);
    if (!testing && !o.output_cert.empty())
      throw std::runtime_error("--output-cert requires a primality test");
    if (o.log_file.empty())
      throw std::runtime_error("--log path must not be empty");
    std::unique_ptr<ResultOutput> output;
    if (testing) {
      output.reset(new ResultOutput(o.log_file, o.output_cert,
                                    {o.file, o.batch, o.factorfile}));
      o.output = output.get();
    }
    if (!o.factorfile.empty())
      load_helpers(o);
    if (o.self) {
      selftest(o);
      return 0;
    }
    unsigned sources =
        (!o.expr.empty()) + (!o.file.empty()) + (!o.batch.empty());
    if (sources != 1)
      throw std::runtime_error(
          "specify exactly one of --expr, --file, --batch");
    if (!o.file.empty()) {
      std::ifstream f(o.file, std::ios::binary);
      if (!f)
        throw std::runtime_error("cannot open expression file");
      std::string data(1048577, 0);
      f.read(data.data(), data.size());
      data.resize(static_cast<size_t>(f.gcount()));
      if (f.bad())
        throw std::runtime_error("expression file read error");
      o.expr = std::move(data);
    }
    if (!o.batch.empty()) {
      std::ifstream f(o.batch);
      if (!f)
        throw std::runtime_error("cannot open batch file");
      std::string s;
      int status = 0;
      while (std::getline(f, s)) {
        if (s.find_first_not_of(" \t\r") == std::string::npos ||
            s[s.find_first_not_of(" \t\r")] == ';')
          continue;
        status = std::max(status, run(s, o));
      }
      return status;
    }
    return run(o.expr, o);
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 2;
  }
}

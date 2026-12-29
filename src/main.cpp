// SPDX-License-Identifier: MIT
#include "analysis.hpp"
#include "backend.hpp"
#include "result_output.hpp"
#include <chrono>
#include <cmath>
#include <csignal>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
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
  const bool neg = (n < 0);
  Z tmp;
  const Z *pn = &n;
  if (neg) {
    tmp = -n;
    pn = &tmp;
  }
  std::vector<uint8_t> bytes;
  bytes.reserve((cp::bits(*pn) + 7u) / 8u + 1u);
  export_bits(*pn, std::back_inserter(bytes), 8, true);
  static constexpr char lut[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2 + (neg ? 1 : 0));
  if (neg)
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
  std::string r;
  r.reserve(s.size() + 8);
  r.push_back('"');
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      r += '\\';
      r += static_cast<char>(c);
    } else if (c == '\n')
      r += "\\n";
    else if (c == '\r')
      r += "\\r";
    else if (c == '\t')
      r += "\\t";
    else if (c < 32)
      r += '?';
    else
      r += static_cast<char>(c);
  }
  r.push_back('"');
  return r;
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
    Z r = gpu ? gpu->multiply(a, b) : cp::mod(cp::fast_mul(a, b), n);
    if (gpu && o.verify && r != cp::mod(cp::fast_mul(a, b), n))
      throw std::runtime_error("CPU multiply MISMATCH");
    return r;
  }
  Z batch_mul_mod(const std::vector<Z> &vals, size_t l, size_t h) {
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    if (gpu && !o.verify)
      return gpu->batch_mul_mod(vals, l, h);
    Z prod = cp::mod(vals[l], n);
    for (size_t i = l + 1; i < h; ++i)
      prod = multiply(prod, vals[i]);
    return prod;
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
        if (!o.quiet && seconds(last) >= o.progress_interval && done > 0) {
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

static int jacobi(int64_t a, const Z &n) {
  return fast_bigmul::jacobi_i64(a, n);
}

static int jacobi_z(const Z &a, const Z &n) {
  if (cp::bits(a) <= 62) {
    int64_t a64 = a.convert_to<int64_t>();
    return fast_bigmul::jacobi_i64(a64, n);
  }
  Z aa = cp::mod(a, n), nn = n;
  int s = 1;
  while (aa != 0) {
    unsigned tz = boost::multiprecision::lsb(aa);
    if (tz) {
      aa >>= tz;
      if (tz & 1u) {
        unsigned r = static_cast<unsigned>(nn.backend().limbs()[0] & 7u);
        if (r == 3 || r == 5)
          s = -s;
      }
    }
    std::swap(aa, nn);
    if ((aa.backend().limbs()[0] & 3u) == 3u &&
        (nn.backend().limbs()[0] & 3u) == 3u)
      s = -s;
    aa = cp::mod(aa, nn);
  }
  return nn == 1 ? s : 0;
}

struct Result {
  std::string status, method;
  std::vector<std::string> evidence;
};

struct LucasPair {
  Z u, v, q;
};

static cp::LucasVResult lucas_v_cpu(const Z &n, const Z &baseV_in,
                                    const Z &baseQ_in, const Z &index,
                                    bool need_v1) {
  const Z P = cp::mod(baseV_in, n), Q = cp::mod(baseQ_in, n);
  if (index == 0)
    return {Z(2) % n, P, Z(1) % n};
  if (index == 1) {
    Z v2 = need_v1 ? cp::mod(cp::fast_sqr(P) - 2 * Q, n) : Z(0);
    return {P, v2, Q};
  }
  Z v0 = Z(2) % n, v1 = P, qk = Z(1) % n;
  const unsigned total = cp::bits(index);
  for (unsigned done = 0; done < total; ++done) {
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    const bool bit1 = boost::multiprecision::bit_test(index, total - 1u - done);
    if (!bit1) {
      Z nv1 = cp::mod(cp::fast_mul(v0, v1) - cp::fast_mul(P, qk), n);
      Z nv0 = cp::mod(cp::fast_sqr(v0) - 2 * qk, n);
      v0 = std::move(nv0);
      v1 = std::move(nv1);
      qk = cp::mod(cp::fast_sqr(qk), n);
    } else {
      Z nv0 = cp::mod(cp::fast_mul(v0, v1) - cp::fast_mul(P, qk), n);
      Z qkq = cp::mod(cp::fast_mul(qk, Q), n);
      Z nv1 = cp::mod(cp::fast_sqr(v1) - 2 * qkq, n);
      v0 = std::move(nv0);
      v1 = std::move(nv1);
      qk = cp::mod(cp::fast_mul(qk, qkq), n);
    }
  }
  return {v0, need_v1 ? v1 : Z(0), qk};
}

static cp::LucasVResult lucas_v_power(Engine &e, const Z &baseV, const Z &baseQ,
                                      const Z &index, bool need_v1,
                                      const std::string &label) {
  if (stopped)
    throw std::runtime_error("interrupted; no result claimed");
  auto stage_start = Clock::now();
  cp::LucasVResult r;
  if (e.gpu) {
    r = e.gpu->lucas_v_power(
        baseV, baseQ, index, need_v1, [&](unsigned done, unsigned total) {
          if (stopped)
            throw std::runtime_error("interrupted; no result claimed");
          if (!e.o.quiet && seconds(e.last) >= e.o.progress_interval &&
              done > 0) {
            std::cerr << "Lucas progress " << done << '/' << total
                      << " bits, elapsed " << seconds(e.o.started)
                      << " s, stage ETA "
                      << (total - done) * seconds(stage_start) / done << " s ["
                      << label << "]\n";
            e.last = Clock::now();
          }
        });
    if (e.o.verify) {
      auto ref = lucas_v_cpu(e.n, baseV, baseQ, index, need_v1);
      if (r.v0 != ref.v0 || (need_v1 && r.v1 != ref.v1) || r.q != ref.q)
        throw std::runtime_error("CPU Lucas V MISMATCH; result invalid");
    }
    return r;
  }
  return lucas_v_cpu(e.n, baseV, baseQ, index, need_v1);
}

// Huffman bit-length-weighted binary product tree: globally minimizes sum(w_j * depth_j)!
struct HNode {
  Z prod;
  int left = -1, right = -1;
  int leaf_idx = -1; // >= 0 iff leaf
};

static int build_huffman_product_tree(const std::vector<cp::Factor> &factors,
                                      std::vector<HNode> &nodes) {
  nodes.clear();
  nodes.reserve(2 * factors.size());
  using QItem = std::pair<double, int>;
  std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
  for (size_t i = 0; i < factors.size(); ++i) {
    int id = static_cast<int>(nodes.size());
    nodes.push_back(HNode{factors[i].q, -1, -1, static_cast<int>(i)});
    double w = (cp::bits(factors[i].q) <= 53)
                   ? std::log2(static_cast<double>(factors[i].q.convert_to<uint64_t>()))
                   : (static_cast<double>(cp::bits(factors[i].q)) - 0.5);
    pq.push({w, id});
  }
  while (pq.size() > 1) {
    auto [wa, a] = pq.top();
    pq.pop();
    auto [wb, b] = pq.top();
    pq.pop();
    int id = static_cast<int>(nodes.size());
    nodes.push_back(HNode{cp::fast_mul(nodes[a].prod, nodes[b].prod), a, b, -1});
    pq.push({wa + wb, id});
  }
  return pq.top().second;
}

// Exact batch coprimality check using GPU modular product + binary-split fallback.
static bool batch_check_coprime(Engine &e, const std::vector<Z> &vals,
                                std::vector<bool> &is_unit,
                                Z &nontrivial_factor) {
  const size_t k = vals.size();
  is_unit.assign(k, false);
  std::vector<size_t> nz;
  nz.reserve(k);
  for (size_t j = 0; j < k; ++j)
    if (vals[j] != 0)
      nz.push_back(j);
  if (nz.empty())
    return true;
  std::vector<Z> nz_vals;
  nz_vals.reserve(nz.size());
  for (size_t idx : nz)
    nz_vals.push_back(vals[idx]);
  std::function<bool(size_t, size_t)> solve = [&](size_t l, size_t h) -> bool {
    Z prod = e.batch_mul_mod(nz_vals, l, h);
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
    if (h - l == 1)
      return true; // degenerate 0 mod N
    size_t mid = l + (h - l) / 2;
    return solve(l, mid) && solve(mid, h);
  };
  return solve(0, nz.size());
}

// Reusable Pocklington core: certifies factors of N-1 up to target_check (returns certified F1 + evidence).
struct SideCert {
  bool composite = false;
  Z certified = 1;
  bool conditional = false;
  std::vector<cp::Factor> certified_factors;
  std::vector<std::string> evidence;
  std::string composite_reason;
};

static SideCert run_pocklington_core(Engine &e, const cp::Side &s,
                                     const std::vector<cp::Factor> &selected_factors,
                                     bool stop_when_sq_gt_n) {
  SideCert out;
  std::vector<cp::Factor> pending;
  for (const auto &f : selected_factors)
    if (f.proven || f.assumed)
      pending.push_back(f);
  if (pending.empty())
    return out;

  std::set<unsigned> known_divisors;
  for (const auto &f : s.factors)
    if (f.proven && f.q <= 2000000)
      known_divisors.insert(f.q.convert_to<unsigned>());
  std::vector<unsigned> proving_bases, fallback;
  std::vector<uint8_t> composite(2000001, 0);
  auto search_start = Clock::now();
  const unsigned n_mod4 = static_cast<unsigned>(e.n.backend().limbs()[0] & 3u);
  for (unsigned base = 2; base <= 2000000 && proving_bases.size() < 64;
       ++base) {
    if (composite[base])
      continue;
    if (uint64_t(base) * base <= 2000000)
      for (unsigned multiple = base * base; multiple <= 2000000;
           multiple += base)
        composite[multiple] = 1;
    if (fallback.size() < 64)
      fallback.push_back(base);
    if (base != 2 && n_mod4 == 1 && known_divisors.count(base))
      continue;
    if (seconds(search_start) > 2.0)
      break;
    if (jacobi(static_cast<int64_t>(base), e.n) == -1)
      proving_bases.push_back(base);
  }
  for (unsigned base : fallback)
    if (std::find(proving_bases.begin(), proving_bases.end(), base) ==
        proving_bases.end())
      proving_bases.push_back(base);

  // If no small prime up to 2,000,000 was a QNR, N is almost certainly a perfect square!
  if (proving_bases.empty() || jacobi(static_cast<int64_t>(proving_bases[0]), e.n) != -1) {
    if (cp::bits(e.n) <= 262144) {
      Z rt = sqrt(e.n);
      if (cp::fast_sqr(rt) == e.n) {
        out.composite = true;
        out.composite_reason = "perfect square factor=0x" + hex(rt);
        return out;
      }
    }
  }

  const Z nm1 = e.n - 1;
  unsigned tested_rounds = 0;
  for (unsigned base : proving_bases) {
    if (pending.empty())
      break;
    bool needs2 = false;
    size_t idx2 = pending.size();
    for (size_t j = 0; j < pending.size(); ++j)
      if (pending[j].q == 2) {
        needs2 = true;
        idx2 = j;
      }
    const bool base_is_qnr = (jacobi(static_cast<int64_t>(base), e.n) == -1);
    if (needs2 && !base_is_qnr) {
      if (!e.o.quiet)
        std::cerr << "skip base=" << base << ": Jacobi != -1 for pending q=2\n";
      continue;
    }
    if (tested_rounds++ >= 64)
      break;
    if (!e.o.quiet)
      std::cerr << "Pocklington base=" << base
                << ", pending factors=" << pending.size()
                << ", certified bits=" << cp::bits(out.certified)
                << "; shared exponent tree\n";

    std::vector<HNode> hnodes;
    const int hroot = build_huffman_product_tree(pending, hnodes);
    Z root_exp, rem_chk;
    cp::fast_divmod(nm1, hnodes[hroot].prod, root_exp, rem_chk);
    if (rem_chk != 0)
      throw std::runtime_error("proof factor product does not divide N-1");

    Z root_val = e.power(base, root_exp, "Pocklington root");
    std::vector<Z> leaves(pending.size());
    std::function<void(int, const Z &)> descend = [&](int u, const Z &x) {
      const HNode &nd = hnodes[u];
      if (nd.leaf_idx >= 0) {
        leaves[static_cast<size_t>(nd.leaf_idx)] = x;
        return;
      }
      Z next_l = e.power(x, hnodes[nd.right].prod, "Pocklington branch");
      descend(nd.left, next_l);
      Z next_r = e.power(x, hnodes[nd.left].prod, "Pocklington branch");
      descend(nd.right, next_r);
    };
    descend(hroot, root_val);

    // Euler criterion shortcut when q=2 & jacobi(base, N) == -1:
    // For prime N, a^((N-1)/2) MUST equal N-1 (0 squarings for Fermat check + instant Carmichael reject!)
    if (needs2) {
      if (leaves[idx2] != nm1) {
        out.composite = true;
        out.composite_reason = "Fermat/Euler witness=" + std::to_string(base);
        return out;
      }
    } else {
      size_t cheapest = 0;
      for (size_t j = 1; j < pending.size(); ++j)
        if (pending[j].q < pending[cheapest].q)
          cheapest = j;
      if (leaves[cheapest] != 1 &&
          e.power(leaves[cheapest], pending[cheapest].q,
                  "Pocklington Fermat check") != 1) {
        out.composite = true;
        out.composite_reason = "Fermat witness=" + std::to_string(base);
        return out;
      }
    }

    std::vector<Z> diffs(pending.size());
    for (size_t j = 0; j < pending.size(); ++j)
      diffs[j] = (leaves[j] == 0) ? nm1 : (leaves[j] - 1);
    std::vector<bool> ok_unit;
    Z bad_factor = 0;
    if (!batch_check_coprime(e, diffs, ok_unit, bad_factor)) {
      out.composite = true;
      out.composite_reason = "nontrivial gcd";
      return out;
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
      if (pending[j].q == 2)
        out.certified <<= pending[j].exponent;
      else
        out.certified =
            cp::fast_mul(out.certified, cp::powz(pending[j].q, pending[j].exponent));
      out.conditional |= pending[j].assumed;
      out.certified_factors.push_back(pending[j]);
      out.evidence.push_back("q=0x" + hex(pending[j].q) +
                             " exponent=" + std::to_string(pending[j].exponent) +
                             " a=" + std::to_string(base));
      if (stop_when_sq_gt_n && fast_bigmul::sq_gt(out.certified, e.n))
        return out;
    }
    pending = std::move(retry);
  }
  return out;
}

static Result pocklington(Engine &e, const cp::Side &s) {
  Result r{"UNPROVEN", "Pocklington N-1 (shared exponent tree)", {}};
  if (!fast_bigmul::sq_gt(s.F, e.n)) {
    r.evidence.push_back("insufficient usable factorization: F^2 <= N");
    return r;
  }
  const auto selected = cp::proof_subset(s, e.n, -1);
  auto sc = run_pocklington_core(e, s, selected.factors, true);
  if (sc.composite) {
    r.status = "COMPOSITE";
    r.evidence.push_back(sc.composite_reason);
    return r;
  }
  r.evidence = std::move(sc.evidence);
  if (fast_bigmul::sq_gt(sc.certified, e.n)) {
    r.status = sc.conditional ? "PRIME_ASSUMING_HELPERS" : "PRIME";
  }
  return r;
}

// Reusable Morrison N+1 core using Pure 2.0-mont/bit V-ladder + 1.0-mont/bit TZ doubling + leaf W_j equivalence!
// Emits standard Morrison (P, Q) certificates 100% compatible with independent GMP lucasu_mod verification!
static SideCert run_morrison_core(Engine &e, const std::vector<cp::Factor> &pending,
                                  const std::function<bool(const Z &)> &is_enough,
                                  int &out_P, int &out_Q, unsigned &out_rounds) {
  SideCert out;
  out_P = 0; out_Q = 0; out_rounds = 0;
  if (pending.empty())
    return out;
  bool needs2 = false;
  for (const auto &f : pending)
    needs2 |= (f.q == 2);

  const unsigned n_mod4 = static_cast<unsigned>(e.n.backend().limbs()[0] & 3u);
  const Z np1 = e.n + 1;

  // Hoist Huffman tree & root exponent OUTSIDE the attempt loop!
  std::vector<HNode> hnodes;
  const int hroot = build_huffman_product_tree(pending, hnodes);
  Z root_exp, rem_chk;
  cp::fast_divmod(np1, hnodes[hroot].prod, root_exp, rem_chk);
  if (rem_chk != 0)
    throw std::runtime_error("proof factor product does not divide N+1");

  size_t cheapest_all = 0;
  for (size_t j = 1; j < pending.size(); ++j)
    if (pending[j].q < pending[cheapest_all].q)
      cheapest_all = j;

  // Single-factor q=2 Riesel/Mersenne fast path when N == 3 mod 4:
  // With Q = -1, V_{(N+1)/2}(P, -1) == 0 (mod N) runs at 1.00 mont/bit on all trailing zeros,
  // and V^2 - D*U^2 = 4*Q^x = 4 proves BOTH U_{N+1} == 0 AND gcd(U_{(N+1)/2}, N) == 1!
  const bool riesel_single2 = (pending.size() == 1 && pending[0].q == 2 && n_mod4 == 3);

  unsigned tested_rounds = 0;
  auto search_start = Clock::now();
  for (int attempt = 0; attempt < 1000000; ++attempt) {
    if (stopped)
      throw std::runtime_error("interrupted; no result claimed");
    if (tested_rounds >= 64 || seconds(search_start) > 10.0)
      break;
    if (attempt == 64 && tested_rounds == 0 && cp::bits(e.n) <= 262144) {
      Z rt = sqrt(e.n);
      if (cp::fast_sqr(rt) == e.n) {
        out.composite = true;
        out.composite_reason = "perfect square factor=0x" + hex(rt);
        return out;
      }
    }
    int64_t P64, Q64, D64;
    if (n_mod4 == 3) {
      P64 = attempt + 1;
      Q64 = -1;
      D64 = P64 * P64 + 4;
    } else if (!needs2 && attempt < 1000) {
      P64 = attempt + 3;
      Q64 = 1;
      D64 = P64 * P64 - 4;
    } else {
      int64_t k = (!needs2) ? (attempt - 1000) : attempt;
      P64 = 1;
      D64 = (5 + 2 * k) * (k % 2 ? -1 : 1);
      Q64 = (1 - D64) / 4;
    }
    const int64_t P = P64, Q = Q64, D = D64;
    // Ultra-fast zero-copy gcd & Jacobi screening (no 512KB big-int copies!)
    auto check_small_gcd = [&](int64_t v) -> uint64_t {
      uint64_t uv = (v < 0) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
      if (uv <= 1ull) return 1ull;
      return fast_bigmul::gcd_u64(fast_bigmul::mod_u64_abs(e.n, uv), uv);
    };
    uint64_t gq = check_small_gcd(Q);
    if (gq > 1ull && Z(gq) < e.n) { out.composite = true; out.composite_reason = "nontrivial discriminant gcd"; return out; }
    uint64_t gd = check_small_gcd(D);
    if (gd > 1ull && Z(gd) < e.n) { out.composite = true; out.composite_reason = "nontrivial discriminant gcd"; return out; }
    if (gq != 1ull || gd != 1ull) continue;
    if (needs2 && jacobi(Q, e.n) != -1) continue;
    if (jacobi(D, e.n) != -1) continue;

    ++tested_rounds;
    if (!e.o.quiet)
      std::cerr << "Morrison round=" << tested_rounds << " P=" << P
                << " Q=" << Q << " D=" << D
                << ", selected factors=" << pending.size()
                << "; shared Lucas V-tree\n";
    auto proof_start = Clock::now();

    if (riesel_single2) {
      // Single factor q = 2, N == 3 mod 4, Q = -1 -> pure 1.0-mont/bit V_{(N+1)/2}(P, -1)!
      auto vr = lucas_v_power(e, Z(P), Z(Q), root_exp, false, "Morrison V_(N+1)/2");
      search_start += Clock::now() - proof_start;
      if (vr.v0 != 0) {
        out.composite = true;
        out.composite_reason = "Lucas V_((N+1)/2) != 0; P=" + std::to_string(P) + " Q=" + std::to_string(Q);
        return out;
      }
      out.certified = Z(1) << pending[0].exponent;
      out.conditional = pending[0].assumed;
      out.certified_factors = {pending[0]};
      out.evidence.clear();
      out.evidence.push_back("q=0x" + hex(pending[0].q) +
                             " exponent=" + std::to_string(pending[0].exponent) +
                             " P=" + std::to_string(P) +
                             " Q=" + std::to_string(Q));
      out_P = static_cast<int>(P); out_Q = static_cast<int>(Q); out_rounds = tested_rounds;
      return out;
    }

    // General Morrison shared V-tree (2.0 mont/bit everywhere + 1.0 mont/bit on root trailing zeros!):
    // At root x = (N+1)/prod(q_j):
    //   - If pending.size() == 1: root IS the sole leaf, compute (V_x, V_{x+1}) -> W_0 = 2*V_{x+1} - P*V_x == D*U_x.
    //   - If pending.size() > 1: root is internal, compute V_x only (1.0 mont/bit on all trailing zeros of x!).
    const bool root_is_leaf = (hnodes[hroot].leaf_idx >= 0);
    auto v_root = lucas_v_power(e, Z(P), Z(Q), root_exp, root_is_leaf, "Morrison root");

    struct LeafV { Z v, qpow, w; };
    std::vector<LeafV> leaves(pending.size());
    if (root_is_leaf) {
      Z w = cp::mod(2 * v_root.v1 - e.multiply(Z(P), v_root.v0), e.n);
      leaves[0] = {v_root.v0, v_root.q, w};
    } else {
      std::function<void(int, const Z &, const Z &)> descend =
          [&](int u, const Z &vx, const Z &qx) {
            const HNode &nd = hnodes[u];
            // Step to left child by right-sibling product
            const bool l_leaf = (hnodes[nd.left].leaf_idx >= 0);
            auto vl = lucas_v_power(e, vx, qx, hnodes[nd.right].prod, l_leaf, "Morrison branch");
            if (l_leaf) {
              // W_j = 2*V_{(k+1)x} - V_x*V_{kx} == D * U_x * U_{(N+1)/q_j} (mod N)!
              Z w = cp::mod(2 * vl.v1 - e.multiply(vx, vl.v0), e.n);
              leaves[static_cast<size_t>(hnodes[nd.left].leaf_idx)] = {vl.v0, vl.q, w};
            } else {
              descend(nd.left, vl.v0, vl.q);
            }
            // Step to right child by left-sibling product
            const bool r_leaf = (hnodes[nd.right].leaf_idx >= 0);
            auto vr = lucas_v_power(e, vx, qx, hnodes[nd.left].prod, r_leaf, "Morrison branch");
            if (r_leaf) {
              Z w = cp::mod(2 * vr.v1 - e.multiply(vx, vr.v0), e.n);
              leaves[static_cast<size_t>(hnodes[nd.right].leaf_idx)] = {vr.v0, vr.q, w};
            } else {
              descend(nd.right, vr.v0, vr.q);
            }
          };
      descend(hroot, v_root.v0, v_root.q);
    }

    // [OPT-LANDMINE-3 MANDATORY SOUNDNESS INVARIANT]:
    // Check batch_check_coprime on ALL W_j FIRST, then lift W_full from cheapest UNIT leaf c!
    // Because ok_unit[c] == true guarantees gcd(D * U_{(N+1)/q_c}, N) == 1,
    // W_full == 0 (mod N) is 100% MATHEMATICALLY EQUIVALENT to U_{N+1} == 0 (mod N)!
    std::vector<Z> leaf_w(pending.size());
    for (size_t j = 0; j < pending.size(); ++j)
      leaf_w[j] = leaves[j].w;
    std::vector<bool> ok_unit;
    Z bad_factor = 0;
    if (!batch_check_coprime(e, leaf_w, ok_unit, bad_factor)) {
      out.composite = true;
      out.composite_reason = "nontrivial Lucas gcd";
      return out;
    }

    size_t full_idx = cheapest_all;
    bool have_unit = false;
    for (size_t j = 0; j < pending.size(); ++j) {
      if (ok_unit[j]) {
        if (!have_unit || pending[j].q < pending[full_idx].q) {
          full_idx = j;
          have_unit = true;
        }
      }
    }
    auto vfull = lucas_v_power(e, leaves[full_idx].v, leaves[full_idx].qpow,
                               pending[full_idx].q, true, "Morrison full check");
    Z w_full = cp::mod(2 * vfull.v1 - e.multiply(leaves[full_idx].v, vfull.v0), e.n);
    if (w_full != 0) {
      out.composite = true;
      out.composite_reason = "Lucas U_(N+1) != 0; P=" + std::to_string(P) + " Q=" + std::to_string(Q);
      return out;
    }

    Z certified = 1;
    bool conditional = false;
    std::vector<cp::Factor> certified_factors;
    for (size_t j = 0; j < pending.size(); ++j) {
      if (!ok_unit[j]) {
        if (!e.o.quiet)
          std::cerr << "unused q=0x" << hex(pending[j].q)
                    << ": Lucas residue=0 in current sequence\n";
        continue;
      }
      if (pending[j].q == 2)
        certified <<= pending[j].exponent;
      else
        certified = cp::fast_mul(certified, cp::powz(pending[j].q, pending[j].exponent));
      conditional |= pending[j].assumed;
      certified_factors.push_back(pending[j]);
      if (is_enough(certified))
        break;
    }
    search_start += Clock::now() - proof_start;
    if (have_unit && is_enough(certified)) {
      out.certified = certified;
      out.conditional = conditional;
      out.certified_factors = std::move(certified_factors);
      out.evidence.clear();
      for (const auto &f : out.certified_factors) {
        out.evidence.push_back("q=0x" + hex(f.q) +
                               " exponent=" + std::to_string(f.exponent) +
                               " P=" + std::to_string(P) +
                               " Q=" + std::to_string(Q));
      }
      out_P = static_cast<int>(P); out_Q = static_cast<int>(Q); out_rounds = tested_rounds;
      return out;
    }
  }
  return out;
}

static Result morrison(Engine &e, const cp::Side &s) {
  Result r{"UNPROVEN", "Morrison N+1 (shared Lucas tree)", {}};
  if (!fast_bigmul::sq_gt(s.F - 1, e.n)) {
    r.evidence.push_back("insufficient proven factorization: (F-1)^2 <= N");
    return r;
  }
  // Select minimal proven factor subset with (F-1)^2 > N plus an adaptive statistical reserve
  // (mu + 2.5*sigma of expected bit loss from small prime failures 1/q_i, excluding deterministic q=2
  // when N == 3 mod 4 & Q == -1). Gives 0 bloat for large primes and >99% 1-round completion for factorials!
  const unsigned n_mod4 = static_cast<unsigned>(e.n.backend().limbs()[0] & 3u);
  const uint64_t half_bits = (static_cast<uint64_t>(cp::bits(e.n)) + 1) / 2;
  auto candidates = s.factors;
  std::sort(candidates.begin(), candidates.end(), [n_mod4](const cp::Factor &a,
                                                           const cp::Factor &b) {
    if (n_mod4 == 1 && (a.q == 2) != (b.q == 2))
      return (b.q == 2); // put q=2 LAST when N == 1 mod 4!
    return cp::factor_weight_bits(a) > cp::factor_weight_bits(b);
  });
  std::vector<cp::Factor> pending;
  Z accF = 1;
  bool reached_min = false;
  double loss_mu = 0.0, loss_var = 0.0;
  uint64_t need_bits = half_bits + 64;
  for (const auto &f : candidates) {
    if (!(f.proven || f.assumed))
      continue;
    if (n_mod4 == 1 && f.q == 2 && reached_min)
      break; // never pull q=2 into reserve when odd factors already exceed sqrt(N)!
    pending.push_back(f);
    const double w = cp::factor_weight_bits(f);
    // q=2 has 0% failure prob when N==3 mod 4 (Q=-1) and small odd primes fail w.p. ~1/q
    if (!(n_mod4 == 3 && f.q == 2) && cp::bits(f.q) <= 30) {
      const double p_fail = 1.0 / static_cast<double>(f.q.convert_to<uint64_t>());
      loss_mu += w * p_fail;
      loss_var += w * w * p_fail * (1.0 - p_fail);
    }
    if (f.q == 2)
      accF <<= f.exponent;
    else
      accF = cp::fast_mul(accF, cp::powz(f.q, f.exponent));
    if (!reached_min && fast_bigmul::sq_gt(accF - 1, e.n)) {
      reached_min = true;
      const uint64_t stat_res = static_cast<uint64_t>(std::ceil(loss_mu + 2.5 * std::sqrt(loss_var)));
      const uint64_t cap_res = std::max<uint64_t>(64ull, half_bits / 2ull);
      need_bits = half_bits + std::max<uint64_t>(64ull, std::min(stat_res, cap_res));
    }
    if (reached_min && cp::bits(accF) >= need_bits)
      break;
  }
  int P = 0, Q = 0;
  unsigned rounds = 0;
  auto sc = run_morrison_core(
      e, pending, [&](const Z &c) { return fast_bigmul::sq_gt(c - 1, e.n); }, P, Q, rounds);
  if (sc.composite) {
    r.status = "COMPOSITE";
    r.evidence.push_back(sc.composite_reason);
    return r;
  }
  if (fast_bigmul::sq_gt(sc.certified - 1, e.n)) {
    r.status = sc.conditional ? "PRIME_ASSUMING_HELPERS" : "PRIME";
    r.evidence = std::move(sc.evidence);
    r.evidence.push_back("U_(N+1)=0; certified same-sequence factor gcds=1; (F-1)^2>N; rounds=" +
                         std::to_string(rounds));
  }
  return r;
}

// Brillhart-Lehmer-Selfridge (BLS) Combined N-1 & N+1 Proof:
//   Certifies F1 | N-1 (Pocklington) and F2 | N+1 (same-sequence Morrison),
//   forms M = lcm(F1, F2) = F1 * F2 / gcd(F1, F2), requires M^2 > N,
//   AND checks mandatory r = N % M divisibility (catches N = 589 = 19*31 trap!).
static Result bls_combined(Engine &e, const cp::Side &s_minus, const cp::Side &s_plus) {
  Result r{"UNPROVEN", "BLS combined N-1/N+1", {}};
  if (!cp::bls_combined_sufficient(s_minus.F, s_plus.F, e.n)) {
    r.evidence.push_back("insufficient combined factorization: lcm(F1,F2)^2 <= N");
    return r;
  }
  // Collect usable factors from both sides sorted by descending bit weight
  std::vector<cp::Factor> f1, f2;
  for (const auto &f : s_minus.factors) if (f.proven || f.assumed) f1.push_back(f);
  for (const auto &f : s_plus.factors)  if (f.proven || f.assumed) f2.push_back(f);
  std::sort(f1.begin(), f1.end(), [](const cp::Factor &a, const cp::Factor &b) {
    return cp::factor_weight_bits(a) > cp::factor_weight_bits(b);
  });
  const unsigned n_mod4 = static_cast<unsigned>(e.n.backend().limbs()[0] & 3u);
  std::sort(f2.begin(), f2.end(), [n_mod4](const cp::Factor &a, const cp::Factor &b) {
    if (n_mod4 == 1 && (a.q == 2) != (b.q == 2)) return (b.q == 2);
    return cp::factor_weight_bits(a) > cp::factor_weight_bits(b);
  });

  // Run Pocklington on N-1 usable factors first
  auto c1 = run_pocklington_core(e, s_minus, f1, true);
  if (c1.composite) {
    r.status = "COMPOSITE";
    r.evidence.push_back(c1.composite_reason);
    return r;
  }
  if (fast_bigmul::sq_gt(c1.certified, e.n)) {
    r.status = c1.conditional ? "PRIME_ASSUMING_HELPERS" : "PRIME";
    r.evidence = std::move(c1.evidence);
    return r;
  }

  // Run Morrison on N+1 usable factors until M = lcm(c1.certified, c2.certified) has M^2 > N
  int P = 0, Q = 0;
  unsigned rounds = 0;
  auto c2 = run_morrison_core(
      e, f2, [&](const Z &f2_cert) { return cp::bls_combined_sufficient(c1.certified, f2_cert, e.n); },
      P, Q, rounds);
  if (c2.composite) {
    r.status = "COMPOSITE";
    r.evidence.push_back(c2.composite_reason);
    return r;
  }
  if (!cp::bls_combined_sufficient(c1.certified, c2.certified, e.n))
    return r;

  const bool both_even = ((c1.certified & 1) == 0) && ((c2.certified & 1) == 0);
  Z M = both_even ? cp::fast_mul(c1.certified >> 1, c2.certified)
                  : cp::fast_mul(c1.certified, c2.certified);
  if (!fast_bigmul::sq_gt(M, e.n))
    return r;

  // MANDATORY BLS soundness check: every prime p | N satisfies p == 1 (mod M) or p == N (mod M).
  // Since M > sqrt(N), the ONLY possible factor < M is r_rem = N mod M (or a divisor of gcd(r_rem, N))!
  Z q_tmp, rem;
  cp::fast_divmod(e.n, M, q_tmp, rem);
  if (rem == 0) {
    r.status = "COMPOSITE";
    r.evidence.push_back("BLS M divides N");
    return r;
  }
  if (rem > 1 && rem < e.n) {
    Z g = cp::gcd(rem, e.n);
    if (g > 1 && g < e.n) {
      r.status = "COMPOSITE";
      r.evidence.push_back("BLS remainder factor=0x" + hex(g));
      return r;
    }
  }
  r.status = (c1.conditional || c2.conditional) ? "PRIME_ASSUMING_HELPERS" : "PRIME";
  r.evidence.insert(r.evidence.end(), c1.evidence.begin(), c1.evidence.end());
  r.evidence.insert(r.evidence.end(), c2.evidence.begin(), c2.evidence.end());
  r.evidence.push_back("BLS lcm(F1,F2)^2>N; r=N%M coprime; P=" + std::to_string(P) +
                       " Q=" + std::to_string(Q));
  return r;
}

static std::string compact_hex_z(const Z &x) {
  const unsigned bx = cp::bits(x);
  if (bx <= 4096u)
    return "0x" + hex(x);
  Z mag = x < 0 ? Z(-x) : x;
  return std::string(x < 0 ? "-bits:" : "bits:") + std::to_string(bx) +
         ",low64=0x" + hex(mag & ((Z(1) << 64) - 1));
}

static bool verify_certified_product(const std::vector<cp::Factor> &fs,
                                     const Z &expected) {
  std::set<Z> seen;
  std::vector<Z> odd_powers;
  unsigned pow2_e = 0;
  for (const auto &f : fs) {
    if (f.q < 2 || f.exponent == 0 || !(f.proven || f.assumed))
      return false;
    if (!seen.insert(f.q).second)
      return false;
    if (f.q == 2)
      pow2_e = f.exponent;
    else
      odd_powers.push_back(cp::powz(f.q, f.exponent));
  }
  Z prod = cp::balanced_product(odd_powers, 0, odd_powers.size());
  if (pow2_e > 0)
    prod <<= pow2_e;
  return prod == expected;
}

// Brillhart-Lehmer-Selfridge (1975) Theorem 5 (N-1 Cubic-Root Proof, 33.33% threshold):
//   - Requires F1 even (mandatory full 2^{v_2(N-1)}) and gcd(F1, R1) == 1 (every factor carries full valuation).
//   - Certifies minimal factor subset via shared-exponent-tree run_pocklington_core().
//   - Verifies N < (B1*F1 + 1)*(2*F1^2 + (r - B1)*F1 + 1) (B1=1) and (s==0 or r^2 - 8*s nonsquare).
static Result bls5_nminus1(Engine &e, const cp::Side &s) {
  Result r{"UNPROVEN", "BLS75 Theorem 5 (N-1 cubic)", {}};
  auto sub = cp::select_bls5_subset(s, e.n, 1);
  if (!sub.eval.valid_preconditions || !sub.eval.bound_ok) {
    r.evidence.push_back(
        "insufficient usable N-1 factorization for BLS75 Theorem 5 "
        "(need even unitary F1 with N < (F1+1)*(2*F1^2+(r-1)*F1+1))");
    return r;
  }
  if (sub.eval.disc_is_square) {
    if (sub.eval.algebraic_factor > 1 && sub.eval.algebraic_factor < e.n) {
      r.status = "COMPOSITE";
      r.evidence.push_back("BLS75 Theorem 5 square discriminant factor=" +
                           compact_hex_z(sub.eval.algebraic_factor));
      return r;
    }
    r.evidence.push_back("BLS75 Theorem 5 discriminant r^2-8*s is a perfect square");
    return r;
  }

  auto sc = run_pocklington_core(e, s, sub.factors, false);
  if (sc.composite) {
    r.status = "COMPOSITE";
    r.evidence.push_back(sc.composite_reason);
    return r;
  }
  if (!verify_certified_product(sc.certified_factors, sc.certified)) {
    r.evidence.push_back("BLS75 Theorem 5 certified factor product mismatch");
    return r;
  }
  auto ev = cp::eval_bls5(e.n, sc.certified, 1, &sc.certified_factors, true);
  if (ev.disc_is_square && ev.algebraic_factor > 1 && ev.algebraic_factor < e.n) {
    r.status = "COMPOSITE";
    r.evidence.push_back("BLS75 Theorem 5 square discriminant factor=" +
                         compact_hex_z(ev.algebraic_factor));
    return r;
  }
  if (!ev.sufficient) {
    r.evidence = std::move(sc.evidence);
    r.evidence.push_back("BLS75 Theorem 5 post-certification check insufficient");
    return r;
  }

  r.status = sc.conditional ? "PRIME_ASSUMING_HELPERS" : "PRIME";
  r.evidence = std::move(sc.evidence);
  r.evidence.push_back("theorem=BLS75 Theorem 5 (N-1 cubic); F1_bits=" +
                       std::to_string(cp::bits(sc.certified)) +
                       " R1_bits=" + std::to_string(cp::bits(ev.R1)) +
                       " F1_even=true gcd(F1,R1)=1 B1=1");
  r.evidence.push_back("s=" + compact_hex_z(ev.s) +
                       " r=" + compact_hex_z(ev.r) +
                       " bound_check=PASS" +
                       " discriminant_check=" +
                       (ev.s == 0 ? std::string("s=0") : std::string("r^2-8*s:nonsquare")) +
                       " witness_gcd_check=PASS");
  return r;
}

// Brillhart-Lehmer-Selfridge (1975) Theorem 17 / 19 (N+1 Cubic-Root Proof, 33.33% threshold):
//   - Requires F2 >= 4 even (mandatory full 2^{v_2(N+1)}) and gcd(F2, R2) == 1.
//   - Certifies factor subset in ONE Lucas sequence (P, Q) via run_morrison_core().
//   - Verifies N < min((B2*F2+1)*(2*F2^2+(B2+r)*F2-1), (B2*F2-1)*(4*F2^2+(B2-r)*F2+1)) (B2=1)
//     and BOTH discriminants (s==0 or r^2+8*s nonsquare) AND ((2*F2-r)^2+8*(s+1) nonsquare).
static Result bls19_nplus1(Engine &e, const cp::Side &s) {
  Result r{"UNPROVEN", "BLS75 Theorem 17/19 (N+1 cubic)", {}};
  auto sub = cp::select_bls19_subset(s, e.n, 1);
  if (!sub.eval.valid_preconditions || !sub.eval.bound_ok) {
    r.evidence.push_back(
        "insufficient usable N+1 factorization for BLS75 Theorem 17/19 "
        "(need even unitary F2>=4 with N < cubic bound)");
    return r;
  }
  if (sub.eval.disc_plus_is_square || sub.eval.disc_minus_is_square) {
    if (sub.eval.algebraic_factor > 1 && sub.eval.algebraic_factor < e.n) {
      r.status = "COMPOSITE";
      r.evidence.push_back("BLS75 Theorem 17/19 square discriminant factor=" +
                           compact_hex_z(sub.eval.algebraic_factor));
      return r;
    }
    r.evidence.push_back("BLS75 Theorem 17/19 discriminant is a perfect square");
    return r;
  }

  std::vector<cp::Factor> pending = sub.factors;
  std::set<Z> chosen;
  for (const auto &f : pending)
    chosen.insert(f.q);
  if (pending.size() > 2 && s.factors.size() > pending.size()) {
    std::vector<cp::Factor> extra;
    for (const auto &f : s.factors) {
      if ((f.proven || f.assumed) && !chosen.count(f.q) && cp::is_unitary_in_side(s, f))
        extra.push_back(f);
    }
    std::sort(extra.begin(), extra.end(), [](const cp::Factor &a, const cp::Factor &b) {
      return cp::factor_weight_bits(a) > cp::factor_weight_bits(b);
    });
    const unsigned n_mod4 = static_cast<unsigned>(e.n.backend().limbs()[0] & 3u);
    double loss_mu = 0.0, loss_var = 0.0;
    for (const auto &f : pending) {
      if (!(n_mod4 == 3 && f.q == 2) && cp::bits(f.q) <= 30) {
        const double w = cp::factor_weight_bits(f);
        const double p_fail = 1.0 / static_cast<double>(f.q.convert_to<uint64_t>());
        loss_mu += w * p_fail;
        loss_var += w * w * p_fail * (1.0 - p_fail);
      }
    }
    const uint64_t third_bits = (static_cast<uint64_t>(cp::bits(e.n)) + 2ull) / 3ull;
    const uint64_t stat_res = static_cast<uint64_t>(std::ceil(loss_mu + 2.5 * std::sqrt(loss_var)));
    const uint64_t need_bits = third_bits + std::max<uint64_t>(32ull, std::min<uint64_t>(stat_res, third_bits / 2ull));
    Z accF = sub.F;
    for (const auto &f : extra) {
      if (cp::bits(accF) >= need_bits)
        break;
      pending.push_back(f);
      accF = cp::fast_mul(accF, cp::powz(f.q, f.exponent));
    }
  }

  int P = 0, Q = 0;
  unsigned rounds = 0;
  auto sc = run_morrison_core(
      e, pending, [&](const Z &c) { return cp::bls19_bound_only(e.n, c, 1); },
      P, Q, rounds);
  if (sc.composite) {
    r.status = "COMPOSITE";
    r.evidence.push_back(sc.composite_reason);
    return r;
  }
  if (sc.certified_factors.empty() ||
      !verify_certified_product(sc.certified_factors, sc.certified)) {
    r.evidence = std::move(sc.evidence);
    r.evidence.push_back("BLS75 Theorem 17/19 insufficient certified same-sequence subset");
    return r;
  }
  auto ev = cp::eval_bls19(e.n, sc.certified, 1, &sc.certified_factors, true);
  if ((ev.disc_plus_is_square || ev.disc_minus_is_square) &&
      ev.algebraic_factor > 1 && ev.algebraic_factor < e.n) {
    r.status = "COMPOSITE";
    r.evidence.push_back("BLS75 Theorem 17/19 square discriminant factor=" +
                         compact_hex_z(ev.algebraic_factor));
    return r;
  }
  if (!ev.sufficient) {
    r.evidence = std::move(sc.evidence);
    r.evidence.push_back("BLS75 Theorem 17/19 post-certification check insufficient");
    return r;
  }

  const int64_t D = static_cast<int64_t>(P) * P - 4LL * Q;
  r.status = sc.conditional ? "PRIME_ASSUMING_HELPERS" : "PRIME";
  r.evidence = std::move(sc.evidence);
  r.evidence.push_back("theorem=BLS75 Theorem 17/19 (N+1 cubic); F2_bits=" +
                       std::to_string(cp::bits(sc.certified)) +
                       " R2_bits=" + std::to_string(cp::bits(ev.R2)) +
                       " F2_even=true gcd(F2,R2)=1 B2=1 P=" + std::to_string(P) +
                       " Q=" + std::to_string(Q) + " D=" + std::to_string(D) +
                       " jacobi(D,N)=-1 rounds=" + std::to_string(rounds));
  r.evidence.push_back("s=" + compact_hex_z(ev.s) +
                       " r=" + compact_hex_z(ev.r) +
                       " bound_check=PASS" +
                       " discriminant_check=" +
                       (ev.s == 0 ? std::string("s=0") : std::string("r^2+8*s:nonsquare")) +
                       ",(2*F2-r)^2+8*(s+1):nonsquare" +
                       " U_(N+1)=0; certified same-sequence factor gcds=1");
  return r;
}

static bool mr(Engine &e, uint64_t base, std::vector<std::string> &ev) {
  Z a = cp::mod(Z(base), e.n);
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
  if (e.gpu && !e.o.verify) {
    int res = e.gpu->mr_square_chain(x, s, []() { return stopped != 0; });
    if (res < 0)
      throw std::runtime_error("interrupted; no result claimed");
    return res == 1;
  }
  // CPU path or --verify path ([BUG-2 FIX]: uses e.multiply() so --verify & SIGINT are honored!)
  for (unsigned r = 1; r < s; ++r) {
    x = e.multiply(x, x);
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
  if (n == 2) {
    out.status = "PRIME";
    return out;
  }
  if ((n & 1) == 0) {
    out.status = "COMPOSITE";
    out.evidence.push_back("factor=2");
    return out;
  }
  // Fast zero-copy trial division up to 997
  for (unsigned p : cp::small_primes()) {
    if (p > 997)
      break;
    if (p == 2)
      continue;
    if (n == p) {
      out.status = "PRIME";
      return out;
    }
    if (fast_bigmul::mod_u64_abs(n, p) == 0ull) {
      out.status = "COMPOSITE";
      out.evidence.push_back("factor=" + std::to_string(p));
      return out;
    }
  }

  Engine e(n, o);
  if (o.mode == "fermat") {
    out.method = "Fermat";
    for (auto base : o.bases) {
      Z a = cp::mod(Z(base), n);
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
      o.mode == "pocklington" || o.mode == "morrison" || o.mode == "bls" ||
      o.mode == "bls5" || o.mode == "bls17" || o.mode == "bls19") {
    const bool need_both =
        (o.mode == "morrison" || o.mode == "bls" || o.mode == "bls17" ||
         o.mode == "bls19");
    const bool allow_proth_shortcut =
        (o.mode == "auto" || o.mode == "prove" || o.mode == "proth");
    auto plan = cp::analyze(t, o.hints, o.helpers, o.trust, o.budget_ms,
                            o.prove_helpers, need_both, allow_proth_shortcut);
    std::string selected =
        (o.mode == "auto" || o.mode == "prove") ? plan.choice : o.mode;
    if (selected == "bls17")
      selected = "bls19";
    if (!o.quiet)
      std::cerr << "selected " << selected
                << "; usable N-1 factor bits=" << cp::bits(plan.minus.F)
                << "; N+1 factor bits=" << cp::bits(plan.plus.F) << '\n';
    Z nm1 = n - 1;
    unsigned s = boost::multiprecision::lsb(nm1);
    Z k = nm1 >> s;
    if (selected == "proth") {
      if (cp::bits(k) > s)
        return {"UNPROVEN", "Proth", {"N is not a Proth number"}};
      out.method = "Proth";
      for (unsigned a = 2; a < 256; ++a) {
        uint64_t g = fast_bigmul::gcd_u64(fast_bigmul::mod_u64_abs(n, a), a);
        if (g > 1 && Z(g) < n) {
          out.status = "COMPOSITE";
          out.evidence.push_back("factor=" + hex(Z(g)));
          return out;
        }
        if (jacobi(static_cast<int64_t>(a), n) != -1)
          continue;
        Z r = e.power(a, nm1 >> 1, "Proth base " + std::to_string(a));
        out.status = (r == nm1) ? "PRIME" : "COMPOSITE";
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
            f.proven = (proof.status == "PRIME");
            f.assumed = !f.proven;
            side.F = cp::fast_mul(side.F, cp::powz(f.q, f.exponent));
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
    if (selected == "morrison" || selected == "recursive-morrison") {
      prove_factors(plan.plus);
      auto r = morrison(e, plan.plus);
      r.evidence.insert(r.evidence.begin(), out.evidence.begin(),
                        out.evidence.end());
      if (r.status != "UNPROVEN" || o.mode == "morrison")
        return r;
    }
    if (selected == "bls5" || selected == "recursive-bls5") {
      prove_factors(plan.minus);
      auto r = bls5_nminus1(e, plan.minus);
      r.evidence.insert(r.evidence.begin(), out.evidence.begin(),
                        out.evidence.end());
      if (r.status != "UNPROVEN" || o.mode == "bls5")
        return r;
    }
    if (selected == "bls19" || selected == "recursive-bls19") {
      prove_factors(plan.plus);
      auto r = bls19_nplus1(e, plan.plus);
      r.evidence.insert(r.evidence.begin(), out.evidence.begin(),
                        out.evidence.end());
      if (r.status != "UNPROVEN" || o.mode == "bls17" || o.mode == "bls19")
        return r;
    }
    if (selected == "bls") {
      prove_factors(plan.minus);
      prove_factors(plan.plus);
      auto r = bls_combined(e, plan.minus, plan.plus);
      r.evidence.insert(r.evidence.begin(), out.evidence.begin(),
                        out.evidence.end());
      if (r.status != "UNPROVEN" || o.mode == "bls")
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
  // 1. Parser & fast decimal/hex checks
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
      {"0x00000010+1", 17},
      {"0^0", 1},
      {"((2*((2*1)^2+1))^2+1)", 101}};
  for (auto &v : valid)
    require(cp::Parser(v.first).parse()->v == v.second, "parser value");
  for (auto &s : {"2/3", "1/0", "2^(-1)", "2^^3", "(2+3", "2 3", "foo(1)", "0x",
                  "2**3", "5#x", "pow(2,3,4)", "1%-2"}) {
    bool bad = false;
    try { cp::Parser(s).parse(); } catch (...) { bad = true; }
    require(bad, "malformed expression accepted");
  }

  // 2. Host fast_mul + divmod + O(D log^2 D) decimal parse on >3.04M bits (anti-O(N^2) gate!)
  {
    Z big_a = (Z(1) << 3100000) + 123456789;
    Z big_b = (Z(1) << 3100000) + 987654321;
    Z prod = cp::fast_mul(big_a, big_b);
    Z q, rem;
    cp::fast_divmod(prod, big_a, q, rem);
    require(q == big_b && rem == 0, "host fast_mul/divmod >3.04M bits");
    // Exact decimal roundtrip at 50k digits
    std::string dec50k(50000, '9');
    dec50k[0] = '1';
    Z parsed = cp::Parser(dec50k).parse()->v;
    require(parsed == cp::powz(Z(10), 49999) + (cp::powz(Z(10), 49999) - 1), "fast decimal parse 50k digits");
  }

  // 3. CUDA arithmetic across 22 sizes (3..100000 bits, hitting tile512/1024/2048/4096, om=1/3/5, scale_a ~ 2^30-1!)
  if (o.backend == "cuda") {
    std::mt19937_64 rng(0x4350503031ULL);
    for (unsigned size : {3u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u,
                          128u, 129u, 255u, 256u, 257u, 521u, 1024u, 2048u,
                          4096u, 16384u, 65536u, 100000u}) {
      Z n = Z(1) << (size - 1);
      for (unsigned i = 0; i < size; i += 64)
        n |= Z(rng()) << i;
      n &= (Z(1) << size) - 1;
      n |= 1;
      if (n < 3) n = 3;
      cp::CudaMod gpu(n, o.device);
      for (unsigned j = 0; j < 5; ++j) {
        Z a, b;
        if (j == 0) { a = n - 1; b = n - 1; }
        else if (j == 1) { a = 0; b = n - 1; }
        else if (j == 2) { a = 1; b = n - 1; }
        else {
          a = 0; b = 0;
          for (unsigned i = 0; i < size; i += 64) { a |= Z(rng()) << i; b |= Z(rng()) << i; }
          a %= n; b %= n;
        }
        require(gpu.multiply(a, b) == cp::mod(cp::fast_mul(a, b), n), "CUDA modular multiplication");
      }
      // Small-base max scale_a ~ 2^30-1 stress test (validates 1<<62 signed carry bias!)
      Z big_small_base = (size >= 31) ? Z((1u << 30) - 3u) : Z(rng() % n);
      Z exp_s = 131071; // exercises W=64 static graph!
      if (size <= 4096) {
        require(gpu.power(big_small_base, exp_s) == boost::multiprecision::powm(cp::mod(big_small_base, n), exp_s, n),
                "CUDA W=64 large scale_a power");
      }
      Z a = rng();
      Z exp = 257;
      require(gpu.power(a, exp) == boost::multiprecision::powm(cp::mod(a, n), exp, n), "CUDA modular power");
      Z ref = cp::mod(a, n);
      for (unsigned i = 0; i < 9; ++i) ref = cp::mod(cp::fast_sqr(ref), n);
      require(gpu.squares(a, 9) == ref, "CUDA repeated square");
      // Lucas V-ladder check against CPU (Q=-1, Q=+1, general Q)
      if (size <= 4096 && n > 15) {
        for (auto pq : {std::pair<int, int>{3, -1}, {5, 1}, {1, -7}}) {
          auto gv = gpu.lucas_v_power(Z(pq.first), Z(pq.second), Z(137), true);
          auto cv = lucas_v_cpu(n, Z(pq.first), Z(pq.second), Z(137), true);
          require(gv.v0 == cv.v0 && gv.v1 == cv.v1 && gv.q == cv.q, "CUDA lucas_v_power match");
          auto gv_tz = gpu.lucas_v_power(Z(pq.first), Z(pq.second), Z(3 * 64), false);
          auto cv_tz = lucas_v_cpu(n, Z(pq.first), Z(pq.second), Z(3 * 64), false);
          require(gv_tz.v0 == cv_tz.v0 && gv_tz.q == cv_tz.q, "CUDA lucas_v_power TZ match");
        }
      }
      if (!o.quiet)
        std::cerr << "selftest arithmetic bits=" << size << " OK\n";
    }

    // 4. >10.48M-bit (nb_2m > 1024) multi-chunk carry resolver gate!
    {
      // 10,600,000 bits -> m >= 524,288, nb_2m >= 1025 > 1024 (exercises resolve_signed_block_cin + patch_signed_carry!)
      Z n10m = (Z(1) << 10600000) - 1;
      cp::CudaMod gpu10m(n10m, o.device);
      require(gpu10m.multiply(n10m - 1, n10m - 1) == 1, "CUDA >10.48M-bit (N-1)^2 == 1");
      require(gpu10m.power(Z(2), Z(17)) == (Z(1) << 17), "CUDA >10.48M-bit 2^17");
      require(gpu10m.power(Z(3), Z(130)) == cp::powz(Z(3), 130), "CUDA >10.48M-bit W=64 3^130");
      if (!o.quiet)
        std::cerr << "selftest >10.48M-bit (nb_2m > 1024) multi-chunk carry gate OK\n";
    }
  }

  // 5. Proof routes + adversarial composite & pseudoprime rejection tests!
  Options opts = o;
  opts.verify = true;
  opts.quiet = true;
  opts.mode = "mr";
  for (auto &s : {"1009", "10007", "65537", "2147483647", "18446744073709551557"})
    require(test(cp::Parser(s).parse(), opts).status == "PRIME", "MR prime misclassified");
  for (auto &s : {"561", "1729", "41041", "1009*1013", "1009*1009", "3215031751",
                  "3825123056546413051", "341550071728321"})
    require(test(cp::Parser(s).parse(), opts).status == "COMPOSITE", "MR composite/Carmichael misclassified");
  // Also test GPU-resident mr_square_chain directly (verify=false) on prime & composite with high s
  if (o.backend == "cuda") {
    Options mr_gpu = opts;
    mr_gpu.verify = false;
    mr_gpu.bases = {2, 3, 5};
    require(test(cp::Parser("3*2^30+1").parse(), mr_gpu).status == "PRIME", "GPU MR high-s prime");
    require(test(cp::Parser("5*2^127+1").parse(), mr_gpu).status == "PRP", "GPU MR 130-bit Proth PRP");
    require(test(cp::Parser("7*2^122+1").parse(), mr_gpu).status == "COMPOSITE", "GPU MR high-s composite");
  }

  // Proth, Pocklington, Morrison (unit Q=-1, Q=+1, general Q, multi-factor tree), BLS combined + adversarial composites
  opts.mode = "prove";
  require(test(cp::Parser("3*2^30+1").parse(), opts).status == "PRIME", "Proth proof");
  opts.mode = "pocklington";
  require(test(cp::Parser("2^31-1").parse(), opts).status == "PRIME", "Pocklington proof 2^31-1");
  require(test(cp::Parser("11!+1").parse(), opts).status == "PRIME", "Pocklington multi-factor 11!+1");
  require(test(cp::Parser("1009*1013").parse(), opts).status == "COMPOSITE", "Pocklington rejects composite");
  require(test(cp::Parser("1009*1009").parse(), opts).status == "COMPOSITE", "Pocklington rejects square");

  opts.mode = "morrison";
  require(test(cp::Parser("2^31-1").parse(), opts).status == "PRIME", "Morrison Riesel/Mersenne Q=-1");
  require(test(cp::Parser("1013").parse(), opts).status == "PRIME", "Morrison N=1 mod 4 general Q");
  require(test(cp::Parser("1009").parse(), opts).status == "PRIME", "Morrison N=1 mod 4 Q=+1");
  require(test(cp::Parser("357!/29-1").parse(), opts).status == "PRIME", "Morrison multi-factor tree 357!/29-1");
  require(test(cp::Parser("1009*1013").parse(), opts).status == "COMPOSITE", "Morrison rejects pq");
  require(test(cp::Parser("1009*1009").parse(), opts).status == "COMPOSITE", "Morrison rejects p^2");
  require(test(cp::Parser("1009*1009*1019").parse(), opts).status == "COMPOSITE", "Morrison rejects p^2*r trap");

  // BLS Combined N-1/N+1: prime AND adversarial composite N = 589 = 19*31 (and 1009*1013)!
  {
    Options bls_o = opts;
    bls_o.mode = "bls";
    require(test(cp::Parser("1009").parse(), bls_o).status == "PRIME", "BLS prime 1009");
    require(test(cp::Parser("1013").parse(), bls_o).status == "PRIME", "BLS prime 1013");
    // Direct BLS check on 589 (bypassing <=997 trial division via direct call!)
    Z n589 = 589;
    cp::Tree t589 = cp::Parser("589").parse();
    auto p589 = cp::analyze(t589, {}, {}, false, 2000, false, true);
    Engine e589(n589, bls_o);
    auto r589 = bls_combined(e589, p589.minus, p589.plus);
    require(r589.status == "COMPOSITE", "BLS MUST reject adversarial composite 589=19*31!");
    require(test(cp::Parser("1009*1013").parse(), bls_o).status == "COMPOSITE", "BLS rejects 1009*1013");
  }

  // 6. fast_isqrt / is_perfect_square + Additive AST common-factor extraction + BLS75 Cubic (Thm 5 & Thm 17/19)!
  {
    // 6a. Exact isqrt / is_perfect_square across small and 100k-bit values
    Z s100k = (Z(1) << 50000) + 0x123456789abcdefULL;
    Z sq100k = cp::fast_sqr(s100k);
    Z rt_out;
    require(cp::is_perfect_square(sq100k, &rt_out) && rt_out == s100k, "is_perfect_square 100k-bit exact");
    require(!cp::is_perfect_square(sq100k - 1), "is_perfect_square 100k-bit sq-1");
    require(!cp::is_perfect_square(sq100k + 1), "is_perfect_square 100k-bit sq+1");
    require(!cp::is_perfect_square(Z(-16)), "is_perfect_square negative");
    require(cp::is_perfect_square(Z(0), &rt_out) && rt_out == 0, "is_perfect_square zero");

    // 6b. Additive AST common-factor extraction (including left-hand 1, >64-bit coeff, residual valuation!)
    auto p_pal = cp::analyze(cp::Parser("10^2000+1213121*10^997+1").parse(), {}, {}, false, 0, false, true);
    require(p_pal.choice == "bls5" && p_pal.minus.cubic_sufficient && cp::bits(p_pal.minus.F) >= 3310u,
            "AST common-factor extraction 2001d palindrome (budget=0)");
    auto p_left1 = cp::analyze(cp::Parser("1+10^2000+1213121*10^997").parse(), {}, {}, false, 0, false, true);
    require(p_left1.choice == "bls5" && p_left1.minus.F == p_pal.minus.F,
            "AST common-factor extraction with left-hand 1+");
    auto p_res = cp::analyze(cp::Parser("3*10^100+7*10^100+1").parse(), {}, {}, false, 0, false, false);
    require(p_res.minus.F == cp::powz(Z(10), 101) && p_res.minus.complete,
            "AST common-factor extraction strips residual sum valuation");
    auto p_bigc = cp::analyze(cp::Parser("10^241-1000000000242420000000001*10^108-1").parse(), {}, {}, false, 0, false, true);
    require(p_bigc.choice == "bls19" && p_bigc.plus.cubic_sufficient,
            "AST common-factor extraction with >64-bit coeff selects bls19");

    // 6c. Real cubic-range primes (34%-50% factored) via auto, prove, bls5, bls19 (with --verify!)
    Options prove_o = opts;
    prove_o.mode = "prove";
    Options bls5_o = opts;
    bls5_o.mode = "bls5";
    auto r_p2001_prove = test(cp::Parser("10^2000+1213121*10^997+1").parse(), prove_o);
    require(r_p2001_prove.status == "PRIME", "prove proves 2001d palindromic prime");
    auto r_p2001 = test(cp::Parser("10^2000+1213121*10^997+1").parse(), bls5_o);
    require(r_p2001.status == "PRIME" && r_p2001.method.find("Theorem 5") != std::string::npos,
            "BLS5 proves 2001d palindromic prime");
    auto r_m38 = test(cp::Parser("10^400+1307*10^155+1").parse(), prove_o);
    require(r_m38.status == "PRIME" && r_m38.method.find("Theorem 5") != std::string::npos,
            "BLS5 proves 38.75% N-1 prime");
    auto r_n121 = test(cp::Parser("10^121-100060001*10^56-1").parse(), prove_o);
    require(r_n121.status == "PRIME" && r_n121.method.find("Theorem 17/19") != std::string::npos,
            "BLS19 proves 121d negative palindromic prime");
    auto r_n241 = test(cp::Parser("10^241-1000000000242420000000001*10^108-1").parse(), prove_o);
    require(r_n241.status == "PRIME" && r_n241.method.find("Theorem 17/19") != std::string::npos,
            "BLS19 proves 241d negative palindromic prime (>64-bit C)");
    auto r_n1m4 = test(cp::Parser("2*5^500+1172*2*5^200-1").parse(), prove_o);
    require(r_n1m4.status == "PRIME" && r_n1m4.method.find("Theorem 17/19") != std::string::npos,
            "BLS19 proves 40.1% N=1 mod 4 prime");
    auto r_p38 = test(cp::Parser("10^400-31*10^155-1").parse(), prove_o);
    require(r_p38.status == "PRIME" && r_p38.method.find("Theorem 17/19") != std::string::npos,
            "BLS19 proves 38.75% N+1 prime");

    // 6d. Adversarial BLS5 square-discriminant composites & precondition boundary rejections!
    {
      // Direct theorem check on cube N = 11^3 = 1331, F1 = 10 -> Delta = 121 = 11^2 -> MUST reject & factor!
      auto e_cube = cp::eval_bls5(Z(1331), Z(10));
      require(e_cube.valid_preconditions && e_cube.bound_ok && e_cube.disc_is_square &&
              !e_cube.sufficient && e_cube.algebraic_factor == 11,
              "BLS5 rejects cube 11^3 via square discriminant");
      // Exact bound equality composite N = 7*73 = 511, F1 = 6 -> bound == 511 -> MUST reject!
      auto e_eq = cp::eval_bls5(Z(511), Z(6));
      require(e_eq.valid_preconditions && !e_eq.bound_ok && !e_eq.sufficient,
              "BLS5 rejects exact bound equality N=511");
      // Semiprime N = (F1+1)*(2*F1+1) with F1 = 10^20 (even, gcd(F1,R1)=1, F1 ~ N^0.5) -> Delta = 1^2!
      Z F1_sp = cp::powz(Z(10), 20);
      Z N_sp = cp::fast_mul(F1_sp + 1, (F1_sp << 1) + 1);
      auto e_sp = cp::eval_bls5(N_sp, F1_sp);
      require(e_sp.valid_preconditions && e_sp.bound_ok && e_sp.disc_is_square &&
              !e_sp.sufficient && e_sp.algebraic_factor == F1_sp + 1,
              "BLS5 rejects semiprime (F1+1)(2*F1+1) via square discriminant");
      // Perfect square N = 1009^2 with F1 = 1008 -> gcd(1008, 1010) = 2 > 1 -> MUST reject precondition!
      auto e_sq = cp::eval_bls5(Z(1009) * 1009, Z(1008));
      require(!e_sq.valid_preconditions && !e_sq.sufficient,
              "BLS5 rejects perfect square 1009^2 via gcd(F1,R1)>1");
      // Odd F1 (5^100) and partial power (2^50 * 5^50 for 10^100) -> MUST reject precondition!
      Z N_pal_tmp = cp::powz(Z(10), 400) + Z(1307) * cp::powz(Z(10), 155) + 1;
      require(!cp::eval_bls5(N_pal_tmp, cp::powz(Z(5), 155)).valid_preconditions,
              "BLS5 rejects odd F1");
      require(!cp::eval_bls5(N_pal_tmp, cp::powz(Z(10), 154)).valid_preconditions,
              "BLS5 rejects partial power gcd(F1,R1)>1");
      // End-to-end algebraic palindrome composite: 10^400 + 10000000001*10^195 + 1 = (10^195+1)*(10^205+1)
      auto r_alg5 = test(cp::Parser("10^400+10000000001*10^195+1").parse(), prove_o);
      require(r_alg5.status == "COMPOSITE", "BLS5 end-to-end rejects algebraic palindrome composite");
      // Trial-division-proof 40%-factored 61d*66d semiprime: (10000000077*10^50+1)*(1000000000000146*10^50+1)
      auto r_sp5 = test(cp::Parser("10000000077001460000011242*10^100+1000010000000223*10^50+1").parse(), prove_o);
      require(r_sp5.status == "COMPOSITE" && !r_sp5.evidence.empty() &&
              r_sp5.evidence[0].find("square discriminant factor=") != std::string::npos,
              "BLS5 end-to-end catches 40% 61d*66d semiprime via square discriminant");
    }

    // 6e. Adversarial BLS19 square-discriminant composites (BOTH k=0 and k=-1 traps!) & boundaries!
    {
      // k = -1 s = 0 trap: N = 119 = 7*17, F2 = 8, s = 0, r = 15 -> Delta_minus = 9 = 3^2!
      auto e119 = cp::eval_bls19(Z(119), Z(8));
      require(e119.valid_preconditions && e119.bound_ok && e119.disc_minus_is_square &&
              !e119.sufficient && e119.algebraic_factor == 7,
              "BLS19 rejects N=119 (s=0, k=-1 trap)");
      // k = -1 trap where Delta_plus = 377 is nonsquare, Delta_minus = 49 = 7^2: N = 803 = 11*73, F2 = 12!
      auto e803 = cp::eval_bls19(Z(803), Z(12));
      require(e803.valid_preconditions && e803.bound_ok && !e803.disc_plus_is_square &&
              e803.disc_minus_is_square && !e803.sufficient && e803.algebraic_factor == 11,
              "BLS19 rejects N=803 via k=-1 discriminant");
      // k = -1 trap N = 3653 = 13*281, F2 = 14 -> Delta_plus = 153 nonsquare, Delta_minus = 441 = 21^2!
      auto e3653 = cp::eval_bls19(Z(3653), Z(14));
      require(e3653.valid_preconditions && e3653.bound_ok && !e3653.disc_plus_is_square &&
              e3653.disc_minus_is_square && !e3653.sufficient && e3653.algebraic_factor == 13,
              "BLS19 rejects N=3653 via k=-1 discriminant");
      // Odd F2, F2=2 (<4), and partial power gcd(F2,R2)>1 -> MUST reject preconditions!
      Z N_n_tmp = cp::powz(Z(10), 400) - Z(31) * cp::powz(Z(10), 155) - 1;
      require(!cp::eval_bls19(N_n_tmp, cp::powz(Z(5), 155)).valid_preconditions,
              "BLS19 rejects odd F2");
      require(!cp::eval_bls19(N_n_tmp, cp::powz(Z(10), 154)).valid_preconditions,
              "BLS19 rejects partial power gcd(F2,R2)>1");
      require(!cp::eval_bls19(Z(17), Z(2)).valid_preconditions,
              "BLS19 rejects F2 < 4");
      // End-to-end algebraic N+1 composites: BOTH Delta_minus and Delta_plus square!
      auto r_alg19m = test(cp::Parser("10^400-9999999999*10^195-1").parse(), prove_o);
      require(r_alg19m.status == "COMPOSITE", "BLS19 end-to-end rejects Delta_minus=square composite");
      auto r_alg19p = test(cp::Parser("10^400+9999999999*10^195-1").parse(), prove_o);
      require(r_alg19p.status == "COMPOSITE", "BLS19 end-to-end rejects Delta_plus=square composite");
      // Trial-division-proof 40%-factored 61d*66d semiprimes: MUST trigger Theorem 17/19 square discriminant!
      auto r_sp19m = test(cp::Parser("10000000163001460000023798*10^100-999989999999983*10^50-1").parse(), prove_o);
      require(r_sp19m.status == "COMPOSITE" && !r_sp19m.evidence.empty() &&
              r_sp19m.evidence[0].find("square discriminant factor=") != std::string::npos,
              "BLS19 end-to-end catches 40% 61d*66d semiprime via k=-1 square discriminant");
      auto r_sp19p = test(cp::Parser("10000000008000490000000392*10^100+999990000000041*10^50-1").parse(), prove_o);
      require(r_sp19p.status == "COMPOSITE" && !r_sp19p.evidence.empty() &&
              r_sp19p.evidence[0].find("square discriminant factor=") != std::string::npos,
              "BLS19 end-to-end catches 40% 61d*66d semiprime via k=0 square discriminant");
    }

    // 6f. Below-cubic-root boundary (~31.65% < 33.33%): prove -> UNPROVEN, auto -> PRP (NEVER PRIME!)
    {
      Options auto_o = opts;
      auto_o.mode = "auto";
      require(test(cp::Parser("10^190+3513*10^60+1").parse(), prove_o).status == "UNPROVEN",
              "Below-cubic N-1 (31.65%) MUST be UNPROVEN in prove mode");
      require(test(cp::Parser("10^190+3513*10^60+1").parse(), auto_o).status == "PRP",
              "Below-cubic N-1 (31.65%) MUST fall back to PRP in auto mode");
      require(test(cp::Parser("10^190-677*10^60-1").parse(), prove_o).status == "UNPROVEN",
              "Below-cubic N+1 (31.65%) MUST be UNPROVEN in prove mode");
      require(test(cp::Parser("10^190-677*10^60-1").parse(), auto_o).status == "PRP",
              "Below-cubic N+1 (31.65%) MUST fall back to PRP in auto mode");
    }
  }

  std::cout << "{\"self_test\":\"PASS\",\"checks\":" << checked << "}\n";
}

static void show_side(const cp::Side &s) {
  std::cout << "{\"value_bits\":" << cp::bits(s.value)
            << ",\"usable_factor_bits\":" << cp::bits(s.F)
            << ",\"budget_exhausted\":"
            << (s.budget_exhausted ? "true" : "false")
            << ",\"complete\":" << (s.complete ? "true" : "false")
            << ",\"sufficient\":" << (s.sufficient ? "true" : "false")
            << ",\"cubic_sufficient\":"
            << (s.cubic_sufficient ? "true" : "false")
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

static unsigned fast_decimal_digits(const Z &mag) {
  if (mag < 10)
    return 1u;
  const unsigned bit = cp::bits(mag);
  // Fast top-53-bit log10 estimate: exact in 99.99999999% of cases (<50 ns!)
  const unsigned shift = (bit > 53u) ? (bit - 53u) : 0u;
  const double top = static_cast<double>((mag >> shift).convert_to<uint64_t>());
  const double log10_lo = std::log10(top) + static_cast<double>(shift) * 0.30102999566398119521;
  const double log10_hi = std::log10(top + 1.0) + static_cast<double>(shift) * 0.30102999566398119521;
  const unsigned d_lo = static_cast<unsigned>(std::floor(log10_lo)) + 1u;
  const unsigned d_hi = static_cast<unsigned>(std::floor(log10_hi)) + 1u;
  if (d_lo == d_hi)
    return d_lo;
  // Rare boundary near 10^k: verify with O(n log n) fast powz(10, d_lo)
  Z boundary = cp::powz(Z(10), d_lo);
  return (mag >= boundary) ? (d_lo + 1u) : d_lo;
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
                         o.prove_helpers, true);
    std::cout << "{\"selected\":" << json(p.choice) << ",\"minus\":";
    show_side(p.minus);
    std::cout << ",\"plus\":";
    show_side(p.plus);
    std::cout << ",\"analysis_seconds\":" << seconds(start) << "}\n";
    return 0;
  }
  if (o.eval) {
    Z magnitude = t->v < 0 ? Z(-t->v) : t->v;
    unsigned digits = fast_decimal_digits(magnitude);
    std::cout << "{\"bits\":" << bit << ",\"digits\":" << digits
              << ",\"parse_seconds\":" << parsing << ",\"low64_hex\":"
              << json(hex(magnitude & ((Z(1) << 64) - 1)));
    if (o.print)
      std::cout << ",\"value_hex\":"
                << json(t->v < 0 ? "-" + hex(magnitude) : hex(magnitude));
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
        x = cp::mod(cp::fast_sqr(x), t->v);
    double elapsed = seconds(tm);
    if (o.verify && e.gpu) {
      Z ref = t->v / 3;
      for (unsigned i = 0; i < o.iterations; ++i)
        ref = cp::mod(cp::fast_sqr(ref), t->v);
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
         << ",\"version\":\"2.1.0\",\"completed_unix_seconds\":"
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
  const size_t max_bytes = std::max<size_t>(16777216u, static_cast<size_t>(o.maxbits) * 2u);
  while (std::getline(f, line)) {
    ++row;
    total += line.size();
    if (total > max_bytes || row > 4096)
      throw std::runtime_error("factor file limit exceeded");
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
        o.hints.push_back(cp::Parser(arg(i), o.maxbits).parse());
      else if (a == "--device")
        o.device = number(arg(i), 64);
      else if (a == "--max-bits")
        o.maxbits = number(arg(i), 33554432);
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
      else if (a == "--self-test" || a == "--selftest")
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
        std::cout << "CudaPrimeProver 2.1.0 (Dec 2026, BLS75 Cubic Thm5/17/19 + Additive AST + Balanced-Signed 2.5-Conv 3-Pass NTT)\n";
        return 0;
      } else if (a == "--help" || a == "-h") {
        std::cout
            << "CudaPrimeProver 2.1.0 (Dec 2026)\n--expr EXPR | --file FILE | --batch "
               "FILE\n--backend cuda|cpu --device N --algorithm "
               "auto|mr|fermat|prove|proth|pocklington|morrison|bls5|bls17|bls19|bls\n--plan "
               "--factor EXPR (repeatable)\n--factors FILE (+/- EXPR per line) "
               "--trust-helpers | --prove-helpers\n--analysis-budget-ms "
               "2000\n--log FILE --output-cert FILE "
               "--json\n--progress-interval SECONDS (default 5)\n--bases 2,3,5 "
               "--verify --quiet --max-bits "
               "4194304 (up to 33554432)\n--eval [--print-value] | --pow BASE "
               "EXPONENT\n--benchmark --iterations N | --self-test\nOperators: "
               "+ - * / % ^ ! #; abs/gcd/lcm/pow. Division is exact.\n^ is "
               "right associative; -2^2=-4; n#=product of primes <=n.\nPRP is "
               "not a proof. Exit: 0 completed/pass, 1 composite/not prime,\n2 "
               "error/interrupted, 3 unproven.\n"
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
        o.mode != "morrison" && o.mode != "bls" && o.mode != "bls5" &&
        o.mode != "bls17" && o.mode != "bls19")
      throw std::runtime_error("invalid mode");
    if (unsigned(o.eval) + unsigned(o.plan) + unsigned(o.bench) +
            unsigned(o.rawpow) + unsigned(o.self) > 1)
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
      const size_t max_bytes = std::max<size_t>(16777216u, static_cast<size_t>(o.maxbits) / 2u + 1048576u);
      std::string data(max_bytes + 1u, 0);
      f.read(data.data(), static_cast<std::streamsize>(data.size()));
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
        auto idx = s.find_first_not_of(" \t\r");
        if (idx == std::string::npos || s[idx] == ';')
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

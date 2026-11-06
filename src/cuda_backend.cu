// SPDX-License-Identifier: MIT
#include "backend.hpp"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <sstream>
namespace cpprove {
namespace {
using U = uint32_t;
using W = uint64_t;
constexpr U P0 = 2013265921, P1 = 1811939329;
void ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}
__host__ __device__ U pm(U a, U e, U p) {
  U r = 1;
  while (e) {
    if (e & 1)
      r = W(r) * a % p;
    a = W(a) * a % p;
    e >>= 1;
  }
  return r;
}
struct Compose {
  __host__ __device__ U operator()(U lo, U hi) const {
    return (hi & 1) | (((hi >> 1) & 1) & (lo & 1)) | ((hi & lo) & 2);
  }
};
__global__ void roots(U *w, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / 2)
    return;
  for (int k = 0; k < 2; ++k) {
    U p = k ? P1 : P0, root = pm(k ? 13 : 31, (p - 1) / n, p);
    w[k * n + i] = pm(root, i, p);
    w[k * n + n / 2 + i] = pm(root, i ? n - i : 0, p);
  }
}
__global__ void pack(const U *a, int len, U *f, int n, int logn) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned j = __brev((U)i) >> (32 - logn);
    U x = i < len ? a[i] : 0;
    f[j] = x;
    f[n + j] = x;
  }
}
__global__ void reorder(const U *a, U *b, int n, int logn) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned j = __brev((U)i) >> (32 - logn);
    b[j] = a[i];
    b[n + j] = a[n + i];
  }
}
template <U p>
__device__ __forceinline__ void butterfly_one(U *f, const U *w, int n, int len,
                                              bool inverse, int i, int k) {
  int j = i % (len / 2), pos = (i / (len / 2)) * len + j + k * n;
  U a = f[pos], b = W(f[pos + len / 2]) *
                    w[k * n + (inverse ? n / 2 : 0) + j * (n / len)] % p;
  U sum = a + b;
  f[pos] = sum >= p ? sum - p : sum;
  f[pos + len / 2] = a >= b ? a - b : a + p - b;
}
__global__ void butterfly(U *f, const U *w, int n, int len, bool inverse) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / 2)
    return;
  // The branch is uniform across each block. Compile-time divisors let nvcc
  // strength-reduce the exact 64-bit modular multiplication in each plane.
  if (blockIdx.y == 0)
    butterfly_one<P0>(f, w, n, len, inverse, i, 0);
  else
    butterfly_one<P1>(f, w, n, len, inverse, i, 1);
}
template <U p>
__device__ __forceinline__ void local_stages(U *f, const U *w, U *data, int n,
                                             bool inverse, int plane) {
  int tid = threadIdx.x, base = blockIdx.x * 1024, offset = plane * n;
  data[tid] = f[offset + base + tid];
  data[tid + 512] = f[offset + base + tid + 512];
  __syncthreads();
  // Bit-reversed input: the first ten DIT stages never cross a 1024-item
  // boundary. The exact same butterflies can therefore share one launch.
  for (int len = 2; len <= 1024; len <<= 1) {
    int j = tid % (len / 2), pos = (tid / (len / 2)) * len + j;
    U a = data[pos];
    U b = W(data[pos + len / 2]) *
          w[offset + (inverse ? n / 2 : 0) + j * (n / len)] % p;
    U sum = a + b;
    data[pos] = sum >= p ? sum - p : sum;
    data[pos + len / 2] = a >= b ? a - b : a + p - b;
    __syncthreads();
  }
  f[offset + base + tid] = data[tid];
  f[offset + base + tid + 512] = data[tid + 512];
}
__global__ void fused_stages_1024(U *f, const U *w, int n, bool inverse) {
  __shared__ U data[1024];
  if (blockIdx.y == 0)
    local_stages<P0>(f, w, data, n, inverse, 0);
  else
    local_stages<P1>(f, w, data, n, inverse, 1);
}
// Small transforms fit entirely in one shared-memory tile per plane.
template <U p, int TILE>
__device__ __forceinline__ void small_local_stages(U *f, const U *w,
                                                  U *data, bool inverse,
                                                  int plane) {
  int tid = threadIdx.x, offset = plane * TILE;
  data[tid] = f[offset + tid];
  data[tid + TILE / 2] = f[offset + tid + TILE / 2];
  __syncthreads();
  for (int len = 2; len <= TILE; len <<= 1) {
    int j = tid % (len / 2), pos = (tid / (len / 2)) * len + j;
    U a = data[pos];
    U b = W(data[pos + len / 2]) *
          w[offset + (inverse ? TILE / 2 : 0) + j * (TILE / len)] % p;
    U sum = a + b;
    data[pos] = sum >= p ? sum - p : sum;
    data[pos + len / 2] = a >= b ? a - b : a + p - b;
    __syncthreads();
  }
  f[offset + tid] = data[tid];
  f[offset + tid + TILE / 2] = data[tid + TILE / 2];
}
template <int TILE>
__global__ void small_fused_stages(U *f, const U *w, bool inverse) {
  __shared__ U data[TILE];
  if (blockIdx.y == 0)
    small_local_stages<P0, TILE>(f, w, data, inverse, 0);
  else
    small_local_stages<P1, TILE>(f, w, data, inverse, 1);
}
__global__ void point(U *a, const U *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    a[i] = W(a[i]) * b[i] % P0;
    a[n + i] = W(a[n + i]) * b[n + i] % P1;
  }
}
__global__ void crt(const U *f, W *c, int n, U inv0, U inv1, U invp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    U a = W(f[i]) * inv0 % P0, b = W(f[n + i]) * inv1 % P1;
    U am = a % P1;
    U delta = b >= am ? b - am : b + P1 - am;
    U t = W(delta) * invp % P1;
    c[i] = a + W(P0) * t;
  }
}
__global__ void chunks(const W *c, U *u, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    U s = c[i] & 65535;
    if (i >= 1)
      s += (c[i - 1] >> 16) & 65535;
    if (i >= 2)
      s += (c[i - 2] >> 32) & 65535;
    if (i >= 3)
      s += (c[i - 3] >> 48) & 65535;
    u[i] = s;
  }
}
__global__ void precarry(const U *u, U *v, U *f, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    U x = (u[i] & 65535) + (i ? u[i - 1] >> 16 : 0);
    v[i] = x;
    f[i] = (x >= 65536 ? 1 : 0) | (x == 65535 ? 2 : 0);
  }
}
__global__ void finish(const U *v, const U *f, U *out, int count, int offset,
                       U seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    int j = i + offset;
    U cin = j ? ((f[j - 1] & 1) | ((f[j - 1] >> 1) & seed)) : seed;
    out[i] = (v[j] + cin) & 65535;
  }
}
__global__ void addprep(const U *a, const U *b, U *v, U *f, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= n) {
    U x = i < n ? a[i] + b[i] : 0;
    v[i] = x;
    f[i] = (x >= 65536 ? 1 : 0) | (x == 65535 ? 2 : 0);
  }
}
__global__ void compare(const U *r, const U *n, U *sub, int l) {
  if (threadIdx.x || blockIdx.x)
    return;
  if (r[l]) {
    *sub = 1;
    return;
  }
  for (int i = l - 1; i >= 0; --i)
    if (r[i] != n[i]) {
      *sub = r[i] > n[i];
      return;
    }
  *sub = 1;
}
__global__ void subprep(const U *r, const U *n, const U *sub, U *v, U *f,
                        int l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < l) {
    U x = *sub ? r[i] + 65535 - n[i] : r[i];
    v[i] = x;
    f[i] = (x >= 65536 ? 1 : 0) | (x == 65535 ? 2 : 0);
  }
}
// Parallel carry preparation; each arithmetic phase is separated by a scan.
__global__ void lucas_diff_prep(const U *a, const U *b, U *v, U *f, int l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < l) {
    U x = a[i] + 65535 - b[i];
    v[i] = x;
    f[i] = (x >= 65536 ? 1 : 0) | (x == 65535 ? 2 : 0);
  }
}
__global__ void lucas_borrow(const U *scan, U *borrow, int l) {
  if (!blockIdx.x && !threadIdx.x)
    *borrow = ((scan[l-1] & 1) | ((scan[l-1] >> 1) & 1)) ? 0 : 1;
}
__global__ void lucas_correction_prep(const U *x, const U *modulus,
                                     const U *flag, U *v, U *f, int l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= l) {
    U val = i < l ? x[i] + (*flag ? modulus[i] : 0) : 0;
    v[i] = val;
    f[i] = (val >= 65536 ? 1 : 0) | (val == 65535 ? 2 : 0);
  }
}
__global__ void lucas_odd_flag(const U *x, U *flag) {
  if (!blockIdx.x && !threadIdx.x) *flag = x[0] & 1;
}
__global__ void lucas_shift(const U *x, U *out, int l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < l) out[i] = (x[i] >> 1) | ((x[i+1] & 1) << 15);
}
__global__ void subfinish(const U *v, const U *f, const U *sub, U *out, int l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < l) {
    U cin = i ? ((f[i - 1] & 1) | ((f[i - 1] >> 1) & *sub)) : *sub;
    out[i] = (v[i] + cin) & 65535;
  }
}
std::vector<U> words(const Z &z, int l) {
  std::vector<U> a;
  export_bits(z, std::back_inserter(a), 16, false);
  a.resize(l);
  return a;
}
Z integer(const std::vector<U> &a) {
  Z z;
  import_bits(z, a.begin(), a.end(), 16, false);
  return z;
}
} // namespace
struct CudaMod::Impl {
  Z modulus, R, mask, negInv;
  int l, n, logn;
  double squareMilliseconds = 0;
  U *w = nullptr, *fa = nullptr, *fb = nullptr, *fn = nullptr, *fi = nullptr,
    *dn = nullptr, *di = nullptr, *t = nullptr, *m = nullptr, *mn = nullptr,
    *r = nullptr, *a = nullptr, *b = nullptr, *u = nullptr, *v = nullptr,
    *f = nullptr, *scan = nullptr, *sub = nullptr,
    *lu = nullptr, *lv = nullptr, *lq = nullptr, *tu = nullptr,
    *tv = nullptr, *tq = nullptr, *bu = nullptr, *bv = nullptr,
    *bq = nullptr, *dbu = nullptr, *lz0 = nullptr, *lz1 = nullptr,
    *lucasTail = nullptr, *lucasOne = nullptr;
  W *c = nullptr;
  void *scratch = nullptr;
  size_t scratchSize = 0;
  std::vector<void *> allocations;
  U *r2 = nullptr;
  cudaGraphExec_t squareGraph = nullptr, mulGraph = nullptr;
  cudaGraphExec_t lucasGraphs[4] = {nullptr, nullptr, nullptr, nullptr};
  template <class T> void alloc(T *&x, size_t count) {
    ck(cudaMalloc((void **)&x, count * sizeof(T)));
    allocations.push_back(x);
  }
  void forward(const U *x, U *out) {
    pack<<<(n + 255) / 256, 256>>>(x, l, out, n, logn);
    stages(out, false);
  }
  void stages(U *x, bool inverse) {
    if (n < 1024) {
      switch (n) {
      case 2: small_fused_stages<2><<<dim3(1, 2), 1>>>(x, w, inverse); break;
      case 4: small_fused_stages<4><<<dim3(1, 2), 2>>>(x, w, inverse); break;
      case 8: small_fused_stages<8><<<dim3(1, 2), 4>>>(x, w, inverse); break;
      case 16: small_fused_stages<16><<<dim3(1, 2), 8>>>(x, w, inverse); break;
      case 32: small_fused_stages<32><<<dim3(1, 2), 16>>>(x, w, inverse); break;
      case 64: small_fused_stages<64><<<dim3(1, 2), 32>>>(x, w, inverse); break;
      case 128: small_fused_stages<128><<<dim3(1, 2), 64>>>(x, w, inverse); break;
      case 256: small_fused_stages<256><<<dim3(1, 2), 128>>>(x, w, inverse); break;
      case 512: small_fused_stages<512><<<dim3(1, 2), 256>>>(x, w, inverse); break;
      default: throw std::runtime_error("unexpected small NTT length");
      }
      return;
    }
    int first = 2;
    if (n >= 1024) {
      fused_stages_1024<<<dim3(n / 1024, 2), 512>>>(x, w, n, inverse);
      first = 2048;
    }
    for (int len = first; len <= n; len <<= 1)
      butterfly<<<dim3((n / 2 + 255) / 256, 2), 256>>>(x, w, n, len, inverse);
  }
  void prefix(int count) {
    ck(cub::DeviceScan::InclusiveScan(scratch, scratchSize, f, scan, Compose{},
                                      count));
  }
  void product(const U *x, const U *y, U *out, const U *cached = nullptr,
               bool square = false) {
    forward(x, fa);
    if (square)
      point<<<(n + 255) / 256, 256>>>(fa, fa, n);
    else if (cached)
      point<<<(n + 255) / 256, 256>>>(fa, cached, n);
    else {
      forward(y, fb);
      point<<<(n + 255) / 256, 256>>>(fa, fb, n);
    }
    reorder<<<(n + 255) / 256, 256>>>(fa, fb, n, logn);
    stages(fb, true);
    crt<<<(n + 255) / 256, 256>>>(fb, c, n, pm(n, P0 - 2, P0),
                                  pm(n, P1 - 2, P1), pm(P0 % P1, P1 - 2, P1));
    chunks<<<(n + 255) / 256, 256>>>(c, u, n);
    precarry<<<(n + 255) / 256, 256>>>(u, v, f, n);
    prefix(n);
    finish<<<(2 * l + 255) / 256, 256>>>(v, scan, out, 2 * l, 0, 0);
  }
  void mont(const U *x, const U *y, U *out, bool square = false) {
    product(x, y, t, nullptr, square);
    product(t, di, m, fi);
    product(m, dn, mn, fn);
    addprep<<<(2 * l + 1 + 255) / 256, 256>>>(t, mn, v, f, 2 * l);
    prefix(2 * l + 1);
    finish<<<(l + 1 + 255) / 256, 256>>>(v, scan, r, l + 1, l, 0);
    compare<<<1, 1>>>(r, dn, sub, l);
    subprep<<<(l + 255) / 256, 256>>>(r, dn, sub, v, f, l);
    prefix(l);
    subfinish<<<(l + 255) / 256, 256>>>(v, scan, sub, out, l);
  }
  void put(U *d, const Z &z) {
    auto h = words(z, l);
    ck(cudaMemcpy(d, h.data(), l * sizeof(U), cudaMemcpyHostToDevice));
  }
  void encode(U *d, const Z &z) {
    put(d, mod(z, modulus));
    mont(d, r2, d);
  }
  Z get(const U *d) {
    std::vector<U> h(l);
    ck(cudaMemcpy(h.data(), d, l * sizeof(U), cudaMemcpyDeviceToHost));
    return integer(h);
  }
  Impl(const Z &N, int device) : modulus(N) {
    if (N < 3 || (N & 1) == 0)
      throw std::runtime_error("CUDA Montgomery modulus must be odd and >=3");
    if (bits(N) > 4194304)
      throw std::runtime_error("CUDA maximum is 4194304 bits");
    ck(cudaSetDevice(device));
    l = (bits(N) + 15) / 16;
    n = 2;
    logn = 1;
    while (n < 2 * l) {
      n *= 2;
      ++logn;
    }
    if (W(l) * 65535 * 65535 >= W(P0) * P1)
      throw std::runtime_error("CRT coefficient range exceeded");
    R = Z(1) << (16 * l);
    mask = R - 1;
    Z inv = 1;
    for (unsigned k = 1; k < unsigned(16 * l);) {
      unsigned next = std::min(unsigned(16 * l), k * 2);
      Z mk = (Z(1) << next) - 1;
      Z low = N & mk;
      inv = (inv * (2 - low * inv)) & mk;
      k = next;
    }
    negInv = (-inv) & mask;
    if (((N * negInv + 1) & mask) != 0)
      throw std::runtime_error("Montgomery inverse validation failed");
    try {
      alloc(w, 2 * n);
      alloc(fa, 2 * n);
      alloc(fb, 2 * n);
      alloc(fn, 2 * n);
      alloc(fi, 2 * n);
      alloc(dn, l);
      alloc(di, l);
      alloc(r2, l);
      alloc(t, 2 * l);
      alloc(m, 2 * l);
      alloc(mn, 2 * l);
      alloc(r, l + 1);
      alloc(a, l);
      alloc(b, l);
      alloc(u, n + 2);
      alloc(v, n + 2);
      alloc(f, n + 2);
      alloc(scan, n + 2);
      alloc(sub, 1);
      alloc(lu, l); alloc(lv, l); alloc(lq, l);
       alloc(tu, l); alloc(tv, l); alloc(tq, l);
       alloc(bu, l); alloc(bv, l); alloc(bq, l); alloc(dbu, l);
       alloc(lz0, l); alloc(lz1, l); alloc(lucasTail, l + 1); alloc(lucasOne, l);
       alloc(c, n);
      ck(cub::DeviceScan::InclusiveScan(nullptr, scratchSize, f, scan,
                                        Compose{}, n + 2));
      ck(cudaMalloc(&scratch, scratchSize));
      allocations.push_back(scratch);
      roots<<<(n / 2 + 255) / 256, 256>>>(w, n);
      put(dn, N);
      put(di, negInv);
      forward(dn, fn);
      forward(di, fi);
      Z rmod = R % N;
      put(r2, (rmod * rmod) % N);
       put(lucasOne, rmod);
      ck(cudaDeviceSynchronize());
      cudaGraph_t graph = nullptr;
      ck(cudaStreamBeginCapture(0, cudaStreamCaptureModeGlobal));
      mont(a, a, a, true);
      ck(cudaStreamEndCapture(0, &graph));
      ck(cudaGraphInstantiate(&squareGraph, graph, 0));
      ck(cudaGraphDestroy(graph));
      graph = nullptr;
      ck(cudaStreamBeginCapture(0, cudaStreamCaptureModeGlobal));
      mont(a, b, a);
      ck(cudaStreamEndCapture(0, &graph));
      ck(cudaGraphInstantiate(&mulGraph, graph, 0));
      ck(cudaGraphDestroy(graph));
      for (int bit = 0; bit < 4; ++bit) {
        graph = nullptr;
        ck(cudaStreamBeginCapture(0, cudaStreamCaptureModeGlobal));
        lucas_bit((bit & 1) != 0, bit >= 2);
        ck(cudaStreamEndCapture(0, &graph));
        ck(cudaGraphInstantiate(&lucasGraphs[bit], graph, 0));
        ck(cudaGraphDestroy(graph));
      }
    } catch (...) {
      release();
      throw;
    }
  }
  void lucas_subtract(const U *x, const U *y, U *out) {
    lucas_diff_prep<<<(l + 255) / 256, 256>>>(x, y, v, f, l);
    prefix(l);
    lucas_borrow<<<1, 1>>>(scan, sub, l);
    finish<<<(l + 255) / 256, 256>>>(v, scan, r, l, 0, 1);
    lucas_correction_prep<<<(l + 1 + 255) / 256, 256>>>(r, dn, sub, v, f, l);
    prefix(l);
    finish<<<(l + 255) / 256, 256>>>(v, scan, out, l, 0, 0);
  }
  void lucas_half(const U *x, const U *y, U *out) {
    addprep<<<(l + 1 + 255) / 256, 256>>>(x, y, v, f, l);
    prefix(l + 1);
    finish<<<(l + 1 + 255) / 256, 256>>>(v, scan, r, l + 1, 0, 0);
    compare<<<1, 1>>>(r, dn, sub, l);
    subprep<<<(l + 255) / 256, 256>>>(r, dn, sub, v, f, l);
    prefix(l);
    subfinish<<<(l + 255) / 256, 256>>>(v, scan, sub, out, l);
    lucas_odd_flag<<<1, 1>>>(out, sub);
    lucas_correction_prep<<<(l + 1 + 255) / 256, 256>>>(out, dn, sub, v, f, l);
    prefix(l + 1);
    finish<<<(l + 1 + 255) / 256, 256>>>(v, scan, lucasTail, l + 1, 0, 0);
    lucas_shift<<<(l + 255) / 256, 256>>>(lucasTail, out, l);
  }
  void lucas_bit(bool one, bool signedQ) {
      mont(lu, lv, tu);
      mont(lv, lv, tv, true);
      if (signedQ)
         ck(cudaMemcpyAsync(tq, lucasOne, l * sizeof(U), cudaMemcpyDeviceToDevice));
       else
         mont(lq, lq, tq, true);
      lucas_subtract(tv, lq, tv);
       lucas_subtract(tv, lq, tv);
      if (one) {
        mont(tu, bv, lz0);
        mont(tv, bu, lz1);
        lucas_half(lz0, lz1, lu);
        mont(tv, bv, lz0);
        mont(tu, dbu, lz1);
        lucas_half(lz0, lz1, lv);
        if (signedQ)
           ck(cudaMemcpyAsync(lq, bq, l * sizeof(U), cudaMemcpyDeviceToDevice));
         else
           mont(tq, bq, lq);
      } else {
        ck(cudaMemcpyAsync(lu, tu, l * sizeof(U), cudaMemcpyDeviceToDevice));
        ck(cudaMemcpyAsync(lv, tv, l * sizeof(U), cudaMemcpyDeviceToDevice));
        ck(cudaMemcpyAsync(lq, tq, l * sizeof(U), cudaMemcpyDeviceToDevice));
      }
  }
  Z decode_device(const U *src) {
    put(b, 1);
    mont(src, b, a);
    ck(cudaStreamSynchronize(0));
    return get(a);
  }
  LucasPairResult lucas_pair_power(const Z &baseU, const Z &baseV,
                                   const Z &baseQ, const Z &index,
                                   const Z &D, Progress progress) {
    if (index < 0) throw std::runtime_error("negative Lucas exponent");
    encode(bu, baseU); encode(bv, baseV); encode(bq, baseQ);
    Z dbuHost = mod(D * baseU, modulus);
    encode(dbu, dbuHost);
    encode(lu, 0); encode(lv, 2); encode(lq, 1);
    Z canonicalQ = mod(baseQ, modulus);
    unsigned graphOffset = (canonicalQ == 1 || canonicalQ == modulus - 1) ? 2 : 0;
    unsigned total = bits(index);
    for (unsigned done = 0; done < total; ++done) {
      unsigned bit = total - 1 - done;
      ck(cudaGraphLaunch(lucasGraphs[graphOffset + (boost::multiprecision::bit_test(index, bit) ? 1 : 0)], 0));
      if ((done + 1) % 128 == 0 || done + 1 == total) {
        ck(cudaStreamSynchronize(0));
        if (progress) progress(done + 1, total);
      }
    }
    ck(cudaStreamSynchronize(0));
    return {decode_device(lu), decode_device(lv), decode_device(lq)};
  }
  void release() {
    for (auto graph : lucasGraphs)
      if (graph) cudaGraphExecDestroy(graph);
    if (squareGraph)
      cudaGraphExecDestroy(squareGraph);
    if (mulGraph)
      cudaGraphExecDestroy(mulGraph);
    for (auto x : allocations)
      cudaFree(x);
    allocations.clear();
  }
  ~Impl() { release(); }
  void square() { ck(cudaGraphLaunch(squareGraph, 0)); }
  void multiply() { ck(cudaGraphLaunch(mulGraph, 0)); }
  Z decode() {
    put(b, 1);
    multiply();
    return get(a);
  }
};
CudaMod::CudaMod(const Z &n, int device) : p(new Impl(n, device)) {}
CudaMod::~CudaMod() = default;
unsigned CudaMod::length() const { return p->n; }
Z CudaMod::multiply(const Z &a, const Z &b) {
  p->encode(p->a, a);
  p->encode(p->b, b);
  p->multiply();
  return p->decode();
}
Z CudaMod::power(const Z &a, const Z &e, Progress progress) {
  if (e < 0)
    throw std::runtime_error("negative modular exponent");
  p->put(p->a, p->R % p->modulus);
  p->encode(p->b, a);
  unsigned total = bits(e);
  for (unsigned done = 0; done < total; ++done) {
    unsigned i = total - 1 - done;
    p->square();
    if (boost::multiprecision::bit_test(e, i))
      p->multiply();
    if ((done + 1) % 128 == 0 || done + 1 == total) {
      ck(cudaStreamSynchronize(0));
      if (progress)
        progress(done + 1, total);
    }
  }
  return p->decode();
}
LucasPairResult CudaMod::lucas_pair_power(const Z &baseU, const Z &baseV,
                                          const Z &baseQ, const Z &index,
                                          const Z &D, Progress progress) {
  return p->lucas_pair_power(baseU, baseV, baseQ, index, D, progress);
}
Z CudaMod::squares(const Z &a, unsigned count) {
  p->encode(p->a, a);
  cudaEvent_t start = nullptr, end = nullptr;
  try {
    ck(cudaEventCreate(&start));
    ck(cudaEventCreate(&end));
    ck(cudaEventRecord(start, 0));
    for (unsigned i = 0; i < count; ++i) {
      p->square();
      if ((i + 1) % 128 == 0)
        ck(cudaStreamSynchronize(0));
    }
    ck(cudaEventRecord(end, 0));
    ck(cudaEventSynchronize(end));
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, start, end));
    p->squareMilliseconds = ms;
    ck(cudaEventDestroy(start));
    start = nullptr;
    ck(cudaEventDestroy(end));
    end = nullptr;
  } catch (...) {
    if (start)
      cudaEventDestroy(start);
    if (end)
      cudaEventDestroy(end);
    throw;
  }
  return p->decode();
}
double CudaMod::last_square_milliseconds() const {
  return p->squareMilliseconds;
}
std::string device_name(int device) {
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, device));
  return prop.name;
}
} // namespace cpprove

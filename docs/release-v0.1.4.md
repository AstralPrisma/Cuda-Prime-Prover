# v0.1.4 — Morrison branch stall fix

## Root cause

The previous `lucas_pair_power()` performed a CPU `boost::cpp_int` extended
Euclid inverse `mod_inverse_host(D * baseU, N)` on every call and reallocated
15 CUDA buffers plus four CUDA graphs. At the Morrison root `baseU = 1`, the
inverse was sub-millisecond, but after entering the Morrison branch the
`26951!/24341` base is the full 35.8M-bit value. With 277 prime factors and 552
branch calls, each call spent about 6.6 s on the CPU inverse, exceeding an hour
before the final CPU GCDs.

## Fix

1. Lucas working buffers are lazily allocated inside `CudaMod::Impl` and reused.
2. A pure-GPU `(U,V,Q)` double-add Lucas chain uses half-scaled NTT inputs
   (`baseU/2`, `baseV/2`, `D*baseU/2`), removing the CPU inverse and the
   `gcd(D*baseU, N) = 1` requirement. The 2-mont/bit Montgomery ladder remains
   for the Morrison root when `baseU/D <= 32 bit`.
3. `power()` reuses the captured graph for exponents below 32 bits, also
   accelerating Pocklington leaf powers.
4. `morrison()` and `pocklington()` use the GPU product-tree
   `batch_check_coprime`; a prime needs one GCD, `g == N` is located by exact
   bisection, and `1 < g < N` proves compositeness immediately.

## Measurements and validation

- `CudaPrimeProver.exe --expr "26951!/24341-1"`:
  `PRIME | 357779 bits | 65.432 s | Morrison N+1 (shared Lucas tree)`.
  The 552 branch calls take 14.6 s and the 277 leaf GCDs 1.4 s.
- `--self-test`: `{"self_test":"PASS","checks":183}` on Windows and WSL2 Linux.
- `--verify`: `116!+1` (Pocklington PRIME), `30!-1` (Morrison PRIME),
  `40!-1` (COMPOSITE), `103!/37-1` (COMPOSITE) all match the independent CPU
  reference with zero divergence.

## Packages

Windows x64 (CUDA 13.3) and Ubuntu 22.04-compatible Linux x86-64 (CUDA 12.8,
GLIBC 2.34) archives contain native `sm_86`, `sm_89`, `sm_100` and `sm_120`
executables, plus a source archive and checksums.

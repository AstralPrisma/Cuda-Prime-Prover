# v0.1.3 — arithmetic backend rewrite

Version 0.1.3 replaces CudaPrimeProver's general modular-multiplication backend.
The expression language, algorithm selection, result meanings, helper semantics
and square-root proof criteria are unchanged.

## Changes

- Use a hybrid `{1, 3, 5, 6} × 2^s` two-prime NTT and a 2.5-convolution
  half-length redundant Montgomery REDC.  The backend keeps `0 ≤ X < 2N` and
  reconstructs the quotient with a half-length cyclic convolution modulo `R−1`.
  CUB scans, the single-thread `compare<<<1,1>>>` subtraction and the
  conditional subtraction inside the loop are gone.
- Derive `N'` on the GPU from a 16-limb CPU seed with Newton doubling, and
  compute `R² mod N` with about 22 Montgomery-form squarings.  Setup at
  2,019,977 bits falls from 18.59 s to 0.182 s; at 3,321,925 bits from 50.17 s
  to 0.556 s.
- Fold a small base into the first convolution (`1.00 mont/bit`).  Large bases
  use a 4/5/6-bit sliding window with DIF-cached odd powers (about
  `1.14–1.17 mont/bit`, versus `1.50` before).
- Replace the Morrison N+1 loop with a Montgomery ladder that shares the
  `V0`/`V1` forward transform: 2 `mont()` per bit for `Q = ±1`, 3 for general
  small `Q`.  For `N ≡ 1 (mod 4)` without the factor `q = 2`, `main.cpp`
  prefers `Q = +1, P = 3, 4, …` so the whole sequence stays on the fast path.
- Split the Conv-3 wrap carry repair into a parallel block-cin kernel
  (about 1.8 µs) and a parallel patch kernel with `atomicMin` (about 2.2 µs),
  removing the 1024-iteration single-thread loop.
- Add `fast_mul()` to `expression.hpp`: a dependency-free two-prime NTT for
  products above 4096 bits, used by `Parser::mul`, `^`, factorial/primorial
  product trees and Pocklington/Morrison trees.  `gcd()` now calls
  `boost::multiprecision::gcd`.
- Format residues with `export_bits` and a lookup table instead of
  `std::ostringstream << std::hex`.  A 3.32M-bit residue formats in 0.002 s
  instead of 65.6 s, and `large-gfn.txt` parses in 0.16 s instead of about 20 s.

## Measurements

RTX 4060 Laptop, Windows 11, CUDA 13.3, CPU idle, versus 0.1.2:

| Workload | bits | 0.1.2 | 0.1.3 | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `2385^2386*2386^2387+1`, complete proof | 53,554 | 7.80 s | 1.56–1.69 s | 4.6–5.0× |
| `8670^8671*8671^8672+1`, complete proof | 226,880 | 61.63 s | 8.50–9.09 s | 6.8–7.3× |
| Morrison `2^4253-1`, complete proof | 4,253 | 1.18 s | 0.275 s | 4.3× |
| `2^65536-159`, square | 65,536 | 0.0917 ms | 0.0353 ms | 2.59× |
| `2^262144-159`, square | 262,144 | 0.1628 ms | 0.0440 ms | 3.70× |
| RGFP-P19, setup / square | 2,019,977 | 18.59 s / 7.714 ms | 0.182 s / 0.107 ms | 102× / 72.0× |
| large-GFN, setup / square | 3,321,925 | 50.17 s / 18.307 ms | 0.556 s / 0.179 ms | 90.2× / 102.2× |

These are single-host before/after measurements, not a cross-GPU scaling claim.
P19 and large-GFN complete proofs were not rerun on 0.1.3; the P19 complete
proof is estimated at about four minutes on this laptop from the measured
square rate.  The earlier RTX 5090 P19 result (831.570 s, completed) predates
this release.

## Validation

- `--self-test`: 183/183 on Windows and WSL2 Linux (arithmetic self-tests plus
  Proth/Pocklington/Morrison/MR `--verify` cases).
- `tests/validate.py`: 181/181 against independent `gmpy2 2.3.0`.
- `tests/test_morrison.py`: 8/8 against `gmpy2.lucasu_mod` and the CPU `--verify`
  path; `tests/test_proof_chains.py`: 20/20.
- Four benchmark residues (65K, 262K, RGFP-P19, large-GFN) have SHA-256
  identical to 0.1.2 output on both Windows and WSL2 Linux.
- The complete-proof rows above finished with `PRIME`; the P19 row remains
  conditional on the trusted P18 helper.

## Downloads

Windows x64 and Linux x86-64 packages contain native `sm_86`, `sm_89`,
`sm_100` and `sm_120` executables, the matching source tree,
`BINARY_SHA256SUMS`, `BUILD-INFO.json` and `SOURCE_COMMIT`.  Only `sm_89` was
runtime-tested on an RTX 4060 Laptop; the other targets are cross-compiled and
cubin-inspected but were not executed on the corresponding GPU.  Result
semantics (`PRP`, `PRIME_ASSUMING_HELPERS`) and JSON evidence export are
unchanged.

The Linux binaries were built on Ubuntu 24.04 / GCC 13.3 and require GLIBC 2.38
and GLIBCXX 3.4.32.  The 0.1.2 Linux packages (GLIBC 2.34 / GLIBCXX 3.4.29)
remain the option for Ubuntu 22.04 hosts; a 22.04 build of 0.1.3 would need a
matching build environment.

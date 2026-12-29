# Changelog

## 2.1.0 (2026-12-29)

- **BLS75 Cubic-Root Deterministic Primality Proofs (33.33%–50% Factor Threshold)**:
  - Implemented **BLS75 Theorem 5 (`N-1` cubic)** (`--algorithm bls5`, auto-selected by `auto`/`prove` when `F_1^2 <= N` and `F_1` reaches the cubic bound): enforces mandatory full `2^{v_2(N-1)}` (`F_1` even) and `gcd(F_1, R_1) == 1`, certifies minimal factor subset via shared-exponent-tree `run_pocklington_core()`, checks exact `N < (B_1 F_1 + 1)(2 F_1^2 + (r - B_1) F_1 + 1)` (`B_1 = 1`) and signed discriminant `Delta = r^2 - 8s` non-square (explicitly factoring and refuting composites when `Delta = t^2`).
  - Implemented **BLS75 Theorem 17/19 (`N+1` cubic)** (`--algorithm bls17`/`bls19`, auto-selected by `auto`/`prove`): enforces mandatory full `2^{v_2(N+1)}` (`F_2 >= 4` even) and `gcd(F_2, R_2) == 1`, certifies minimal same-sequence Lucas subset via `run_morrison_core()`, checks exact two-branch cubic bound `N < min((B_2 F_2 + 1)(2 F_2^2 + (B_2 + r) F_2 - 1), (B_2 F_2 - 1)(4 F_2^2 + (B_2 - r) F_2 + 1))` and **both** signed remainder discriminants `Delta_+ = r^2 + 8s` (`k = 0`) and `Delta_- = (2 F_2 - r)^2 + 8(s + 1)` (`k = -1`), eliminating `r ~ 2 F_2` bound collapse and `k = -1` composite false positives.
  - Added `fast_isqrt()` (`mpz_sqrt` under GMP; O(n log n) precision-doubling Newton via `fast_divmod` on Windows) and O(1)/zero-copy modular QR pre-filtered `is_perfect_square()`, plus full auditable theorem/bound/discriminant fields in `--json` / `--output-cert` / `--plan` (`cubic_sufficient`).
- **Additive AST Common-Factor Extraction & Bug Fix**:
  - Upgraded `analyze_side()` (`src/analysis.hpp`) to flatten additive `+/-` expressions (`10^(2m) + C*10^(m-r) + 1`, `10^(2m) - C*10^(m-r) - 1`, `1 + A + B`, `10^2718281 - 5*10^1631138 - 5*10^1087142 - 1`, including `>64`-bit coefficients), intersect per-term proven small prime-power valuations, verify via a single `fast_divmod` (`rem == 0`), and strip any residual sum valuation in milliseconds (79 ms on 325,799 digits; 209 ms on 2.72M digits).
  - Fixed explicit `--algorithm pocklington`/`bls5` on Proth numbers (e.g., `65537`) skipping `analyze_side(t, -1)` due to `is_proth` early return.
- **Validation**:
  - Expanded `--self-test` to **381/381 PASS** (both Linux & Windows RTX 4060 `sm_89` + unified), added `tests/test_bls75_cubic.py` (**52/52 PASS**, incl. end-to-end GPU proof of 325,799-digit palindromic prime `10^325798+31622522613*10^162894+1`, 2,001d palindrome, 4 `N+1` BLS19 primes with `--verify` & independent `gmpy2` checks, 40%-factored 61d×66d semiprime square-discriminant refutations, and 31.65% below-cubic boundary tests), plus full original regression suites green (`validate.py` 181/181, `test_structural_analysis.py` 29/29, `test_morrison.py` 8/8, `test_proof_chains.py` 20/20) and 0-spill / 0-LOCAL / 0-STACK across all 10 release binaries.

## 2.0.0 (2026-12-24)

- **Balanced-Signed 2.5-Conv & NTT Architecture**:
  - Upgraded from unsigned `g<=22, s<=20` to **Balanced-Signed 2.5-Conv (`g<=23, s<=21`)**, doubling CRT capacity (`-25%` NTT length at 4M bits, extending ceiling to 188M bits / 56.8M digits).
  - Eliminated 5-pass NTT cliff across 200K-1.5M bits (`top_fused_smallG`), fixed Stage-2 bank conflicts, added 0-conflict `tile512`/`tile1024`, unified workspace slab, and reduced launches/sq to 15 with static `W=64` device-cursor graphs + persistent Lucas graphs.
  - Lowered `mont_mul_lazy` to 3 SASS instructions (`KBN_OPT_MONT3`), replaced `ISETP+@P` with `IMNMX`, fused Lucas `±P*Qk`/`±2*Qk` directly into `crt_cyclic_add_carry_signed_kernel` (`+12.77%` LOO gain), achieving **0 spill, 0 CALL, 0 LOCAL, 0 STACK** across all 386 compiled kernels on `sm_86/89/100/120` and **0 `compute-sanitizer` errors**.
  - Core squaring **1.19x-1.50x** faster across 50K-4M bits on RTX 4090 (`η_eff` up to `77.3%`).
- **Prover & Algorithm Breakthroughs**:
  - Replaced Morrison `lucas_pair_uvq_gpu` (`4.2-5.7 mont/bit`) with **pure 2.0-mont/bit V-ladder** + **1.0-mont/bit trailing-zero squaring** + adaptive reserve + Riesel `q=2` shortcut: `26951!/24341-1` (357,779 bits) drops from `>120 s` to **`19.70 s`** (**25.0x** vs PFGW); `t=8,d=2,x=170(-)` drops from `3.86 s` to **`0.49 s`** (**7.9x**) on RTX 4060.
  - Added **BLS Combined `N-1`/`N+1`** (`--algorithm bls` & `auto`), **Huffman bit-length-weighted product trees**, **2-conv fast `decode()`**, and **GPU-resident Miller-Rabin** (`>10x` on 382K bits).
- **Host Zero-GMP Engine & Correctness Hardening**:
  - Added `fast_bigmul.hpp`: static `libgmp.a` on Linux; 2-tier 19/16-bit 2-thread 0-`divq` Shoup+Mont NTT (up to 268.4M product bits) + guard-bit-contracted Newton `newton_recip`/`divmod`/`pow2_mod` (`cur=48, next=2*cur-4`, eliminating `C_{k+1}=C_k^2+1` precision drift) on Windows (`/MT`, only `KERNEL32.dll`).
  - Resolved 62-bit signed carry bias for large `scale_a`, Morrison `p^2*r` unit-leaf soundness invariant, BLS `lcm(F_1, F_2)` + `r = N % M` check, `>10.48M`-bit multi-chunk carry resolver, and expanded `--self-test` to **343/343 PASS**.

## 0.1.7 — 2026-12-17

- Add zero-DIF cached forward-NTT squaring (`ntt_tile2048_cached_sq_kernel` / `ntt_tile4096_cached_sq_kernel`) for Lucas/Morrison V-ladders (3 -> 2 forward NTTs/bit, +9.4% Morrison on RTX 4060).
- Coalesce cached spectrum `mul` reads/writes in `tile2048`/`tile4096` (+14.8% Pocklington on RTX 4060) and add `sm_count >= 80`-gated `tile_log` selection for RTX 4090/5090 saturation without regressing RTX 4060.
- Fix `g >= 22` `>> 3*g` shift UB in CRT carry kernels (`src/cuda_backend.cu`).
- Raise host `fast_mul` cutoff from 190k to 4M limbs and replace `O(D^2)` decimal literal parser with `O(D log^2 D)` divide-and-conquer (`src/expression.hpp`).
- Optimize Morrison factor selection (`src/main.cpp`) to avoid `O(B^2)` squaring and 2x over-selection.
- Validation: `--self-test` PASS (183/183 checks) on both Windows (CUDA 13.3) and Linux (Ubuntu 22.04 CUDA 12.8, `max GLIBC 2.34`).

## 0.1.6 — 2026-12-15

- Fix missing `r.evidence` population in Morrison N+1 proof completion (`src/main.cpp`).
- Cache small-exponent squaring graphs (`e_sq4`/`e_sq8`/`e_sq16`/`e_sq64`) and add 4-bit pattern CUDA graphs in `src/cuda_backend.cu` to reduce host launch overhead.
- Rebuild all 4-SM (`sm_86`, `sm_89`, `sm_100`, `sm_120`) executables for Windows x64 (CUDA 13.3, Driver R580+) and Ubuntu 22.04 Linux x86-64 (CUDA 12.8, `max GLIBC 2.34`, static `cudart`/`libstdc++`/`libgcc`, Driver R570+).
- Validation: `--self-test` PASS (183/183 checks) on both Windows and Linux (`sm_89`, RTX 4060 Laptop).

## 0.1.5 — 2026-12-07

- Add 3-pass fused mixed-radix top-group NTT (`R ∈ {1, 3, 5}`, `G ∈ {4..8}`)
  with zero-bank-conflict `C=32` shared memory, compact 1-root Montgomery
  twiddles, half-zero forward skip, and `tile_log=12` for `len >= 262,144`.
- Optimize `crt_linear_scale_carry_kernel` and `crt_cyclic_add_carry_kernel`
  with `SWIZ64` shared memory, warp-shuffle 4-element boundary exchange,
  coalesced `swiz32_8` stores, and coalesced `t_u32` loads.
- Upgrade Linux release builds to Ubuntu 22.04 / CUDA 13.0.88 (`GLIBC 2.34`,
  static CUDA/libstdc++/libgcc) alongside Windows CUDA 13.3. **NVIDIA Driver
  R580+ is now required on both Windows and Linux.**
- Measured on RTX 5090 (`sm_120`): 1M-digit `1814570323033282^65536+1`
  squaring improves from 0.0641 ms/sq to **0.0486 ms/sq (+31.9%)**, bit-exact
  residue SHA `6b90827ff472d0fa`.
- Validation: `--self-test` PASS (183/183 checks) on both RTX 5090 Linux and
  RTX 4060 Laptop Windows.

## 0.1.4 — 2026-12-05

- Fix the Morrison N+1 branch stall on `26951!/24341-1`. The old path performed
  an O(B²) CPU modular inverse and reallocated 15 CUDA buffers plus four CUDA
  graphs on every branch call; after the Morrison root the 35.8M-bit base made
  each of 552 calls take about 6.6 s.
- Keep the Lucas working buffers resident in `CudaMod::Impl` and reuse them.
- Add a pure-GPU `(U,V,Q)` double-add Lucas chain with half-scaled NTT inputs,
  removing `mod_inverse_host` and the `gcd(D·baseU, N)=1` requirement. Keep the
  2-mont/bit Montgomery ladder for the Morrison root when the base is small.
- Add a small-exponent fast path that reuses the captured graph, also speeding
  up Pocklington leaf powers.
- Replace the O(k) CPU big-integer GCDs in `morrison()` and `pocklington()`
  with a GPU product-tree coprime check (`batch_check_coprime`); one GCD on a
  prime, exact bisection for `g == N`, immediate composite for `1 < g < N`.
- Measured on RTX 4060 Laptop: `26951!/24341-1` (357,779 bits) `PRIME` in
  65.432 s; 552 branch calls 14.6 s; 277 leaf GCDs 1.4 s.
- Validation: `--self-test` PASS with 183 checks on Windows and WSL2 Linux;
  `--verify` matches the independent CPU implementation on `116!+1`,
  `30!-1`, `40!-1` and `103!/37-1` with zero divergence.
- Linux packages use Ubuntu 22.04.5 / CUDA 12.8.93, GLIBC 2.34 and static
  CUDA/libstdc++/libgcc; Windows packages use CUDA 13.3.
## 0.1.3 — 2026-12-02

- Replace the general modular-multiplication backend with a 2.5-convolution
  half-length redundant Montgomery REDC over a hybrid `{1, 3, 5, 6} × 2^s`
  two-prime NTT.  The reduction keeps `0 ≤ X < 2N`, removes CUB scans and the
  single-thread compare/subtract, and reconstructs the quotient with a
  half-length cyclic convolution modulo `R−1`.
- Move setup to the GPU: only a 16-limb seed for `N'` is computed on the CPU;
  Newton doubling produces the remaining limbs, and `R² mod N` comes from about
  22 squarings in Montgomery form.  Setup at 2.02M bits falls from 18.59 s to
  0.182 s and at 3.32M bits from 50.17 s to 0.556 s.
- Fold small bases into the first convolution (`1.00 mont/bit`), use a
  4/5/6-bit sliding window with cached odd powers for large bases, and replace
  the Morrison N+1 loop with a Montgomery ladder (2 `mont()`/bit for `Q = ±1`).
  `main.cpp` prefers `Q = +1` parameter sets for `N ≡ 1 (mod 4)` when the factor
  `q = 2` is not required.
- Remove the CPU O(n²) paths: `expression.hpp` gains a pure-C++ two-prime NTT
  `fast_mul()` for products above 4096 bits and delegates `gcd()` to Boost;
  `hex()` uses `export_bits` and a lookup table.  Parsing `large-gfn.txt` drops
  from about 20 s to 0.16 s, and formatting a 3.32M-bit residue from 65.6 s to
  0.002 s.
- Split the Conv-3 wrap carry repair into a parallel block-cin kernel and a
  parallel patch kernel, removing the 1024-iteration single-thread loop.
- Measured on RTX 4060 Laptop: `2385^2386*2386^2387+1` 7.80 s → 1.56–1.69 s;
  `8670^8671*8671^8672+1` 61.63 s → 8.50–9.09 s; Morrison `2^4253-1`
  1.18 s → 0.275 s; P19 square 7.714 ms → 0.107 ms; large-GFN square
  18.307 ms → 0.179 ms.
- Validation: `--self-test` 183/183 on Windows and WSL2 Linux;
  `tests/validate.py` 181/181 against gmpy2 2.3.0; `test_morrison.py` 8/8;
  `test_proof_chains.py` 20/20; benchmark residues identical to 0.1.2.
- No new external dependency; the build still needs CUDA, a C++17 host
  compiler and Boost 1.83 or newer headers.
- The Linux packages are built on Ubuntu 24.04 / GCC 13.3 and require GLIBC 2.38
  and GLIBCXX 3.4.32; the 0.1.2 Linux packages (GLIBC 2.34) remain the option
  for Ubuntu 22.04 hosts.

## 0.1.2 — 2026-11-07

- Resident Lucas-pair CUDA Graphs with parallel modular half/subtraction and
  an optimized path when Q^k is ±1.
- Shared distinct-factor Morrison index tree; derive the full U_(N+1) check
  from a leaf instead of scanning a second full-length exponent.
- Broader parameter search, Jacobi(Q,N) screening for q=2, and Q=-1 sequences
  for N=3 mod4; use extra factors certified within the same sequence to avoid
  unnecessary complete retries. The conservative square-root proof bound is unchanged.
- CPU U/V/Q comparison under `--verify`, independent Lucas recurrence tests,
  and GMP proof-evidence regression tests.
- Complete 357779-bit `26951!/24341-1` proof: PRIME in one parameter round,
  571.159 s on RTX 4060 Laptop. Independent PFGW N+1 proof: 493.293 s.
- Fuse all NTT stages below 1024 points; on the 3914-bit fixture, the square
  graph shrinks from 90 to 42 kernel nodes. Three-run median complete proof
  improves 1.31x (automatic Proth) and 1.50x (forced Pocklington).
- Measured small Pocklington candidates and documented the remaining arithmetic
  and scheduling limits in [docs/pocklington-small.md](docs/pocklington-small.md).

## 0.1.1 — first public release

- General integer-expression input, CUDA exact NTT/CRT Montgomery arithmetic,
  PRP tests, and supported N−1/N+1 primality proofs.
- Structural factor propagation for powers, products, exact division, factorials
  and primorials; signed, expression-valued prime-factor helpers.
- Shared Pocklington exponent trees, retained certified factors, and broader
  witness search for factorial candidates.
- Fused initial NTT stages, compact terminal summaries, complete JSON logs,
  `--output-cert`, and cumulative elapsed-time display.
- Windows/Linux release builds for sm_86, sm_89, sm_100 and sm_120.
- MIT license for project-authored code, with separate dependency notices.

Performance measurements and their estimate/runtime-validation limits are in
[docs/performance.md](docs/performance.md) and [docs/validation.md](docs/validation.md).

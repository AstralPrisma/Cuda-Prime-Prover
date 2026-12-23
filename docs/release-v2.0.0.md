# CudaPrimeProver 2.0.0 Release Notes (2026-12-24)

- **Balanced-Signed 2.5-Conv 3-Pass NTT** (`g<=23, s<=21`, 188M-bit ceiling, `-25%` NTT length at 4M bits), **0 spill / 0 CALL / 0 `compute-sanitizer` errors** across all 386 kernels on `sm_86/89/100/120`.
- **2.0-mont/bit Morrison V-ladder + fused Lucas subtract + adaptive reserve**: `26951!/24341-1` in **`19.70 s`** on RTX 4090 (**25x** vs PFGW); `3.86 s -> 0.49 s` (**7.9x**) on RTX 4060 for 10.6K-bit Catena Siderum Morrison proofs.
- **BLS Combined `N-1`/`N+1`**, **Huffman product trees**, **GPU-resident Miller-Rabin (`>10x`)**, and **`fast_bigmul.hpp`** (static GMP on Linux; 2-tier 0-`divq` NTT + guard-bit-contracted Newton `divmod`/`pow2_mod` on Windows zero-DLL `/MT`).
- Verified **343/343** `--self-test` PASS on both RTX 4090 (Linux CUDA 12.8, `GLIBC_2.34`) and RTX 4060 (Windows CUDA 13.3 `/MT`).

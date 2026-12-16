# v0.1.7 — Zero-DIF Cached Lucas Squaring, Coalesced Mul Spectrum, 4M-Limb CPU NTT & Audit Fixes

## Highlights

1. **Zero-DIF Cached Forward-NTT Squaring for Morrison/Lucas (`src/cuda_backend.cu`)**:
   - Eliminated redundant forward NTT recomputation on `V0^2` / `V1^2` in every bit of the Lucas V-ladder (`ntt_tile2048_cached_sq_kernel` / `ntt_tile4096_cached_sq_kernel`), cutting forward NTTs from 3 to 2 per bit (+9.4% Morrison speedup verified on RTX 4060).
2. **Coalesced Cached Spectrum Layout & High-SM Saturation (`src/cuda_backend.cu`)**:
   - Switched cached spectrum `mul` reads/writes to unit-stride coalesced layout in `tile2048`/`tile4096` (+14.8% Pocklington speedup verified on RTX 4060) and added `sm_count >= 80`-gated `tile_log` selection to saturate RTX 4090/5090 SMs without any regression on RTX 4060.
3. **UB & Performance Cliff Fixes (`src/cuda_backend.cu`, `src/expression.hpp`, `src/main.cpp`)**:
   - Fixed `g >= 22` shift-by-`3*g >= 64` UB in `crt_linear_scale_carry_kernel` & `crt_cyclic_add_carry_kernel`.
   - Raised host `fast_mul` cutoff from 190k to 4M limbs (eliminating >3M-bit `O(N^2)` fallback) and upgraded decimal literal parsing to `O(D log^2 D)` divide-and-conquer.
   - Replaced `O(B^2)` Boost squaring & `F^4 > N^3` 2x factor bloat inside `morrison()` factor selection with `fast_mul` and a 64-bit reserve.

## Validation

- `--self-test` PASS (**183/183 checks**) on both RTX 4060 Laptop Windows (`sm_89`, CUDA 13.3) and Ubuntu 22.04 Linux (`sm_89`, CUDA 12.8).
- RTX 4060 A/B verified: Morrison `2*23^3000-1` (`1.365s -> 1.248s`, **+9.4%**), Pocklington `3000!+1` (`1.359s -> 1.184s`, **+14.8%**).
- ELF ABI audit on all 4 Linux binaries (`sm_86/89/100/120`): `max GLIBC_2.34`, zero dynamic `libstdc++`/`libgcc_s`.

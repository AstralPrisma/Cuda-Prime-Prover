# v0.1.5 — 3-Pass Fused Mixed-Radix NTT, SWIZ64 Coalesced Carry & Unified CUDA 13

## Highlights

1. **3-Pass Fused Mixed-Radix Top-Group NTT (`R ∈ {1, 3, 5}`, `G ∈ {4..8}`)**:
   - Replaces multi-pass global outer NTT stages with a single fused top-group kernel using zero-bank-conflict `C=32` shared memory, compact 1-root Montgomery twiddle tables (<= 32 KB, L1/L2 resident), and half-zero forward input skip.
   - Enables `tile_log = 12` (`tile = 4096`) when `len >= 262,144` while keeping `tile = 2048` at `len = 131,072` for full SM occupancy.
2. **Zero-Bank-Conflict `SWIZ64` + Coalesced Carry Kernels**:
   - Uses `SWIZ64` bank-conflict-free shared memory, warp-shuffle 4-element block boundaries, 100% coalesced `swiz32_8` carry stores, and coalesced `t_u32` loads across `crt_linear_scale_carry_kernel` and `crt_cyclic_add_carry_kernel`.
3. **Unified CUDA 13 Toolchain (NVIDIA Driver R580+ Required)**:
   - Both **Windows x64 (CUDA 13.3)** and **Linux x86-64 (Ubuntu 22.04, CUDA 13.0.88, max `GLIBC 2.34`, static cudart/libstdc++/libgcc)** packages now use CUDA 13 and **require NVIDIA Driver R580 or newer** (no CUDA Toolkit installation required).

## Measurements & Verification

- **RTX 5090 (`sm_120`, Ubuntu 22.04, CUDA 13.0)**:
  - `1814570323033282^65536+1` (3,321,925 bits / 1M digits): `core_ms_per_square` improved from **0.0641 ms → 0.0486 ms** (**+31.9% faster**), `res_sha = 6b90827ff472d0fa` bit-identical to v0.1.4.
  - `--self-test`: `{"self_test":"PASS","checks":183}`.
- **RTX 4060 Laptop (`sm_89`, Windows 11, CUDA 13.3, power-capped)**:
  - `1814570323033282^65536+1`: `core_ms_per_square = 0.1638 ms`.
  - `2385^2386*2386^2387+1` (53,554 bits): `PRIME | 1.760 s | Pocklington N-1 (shared exponent tree)`.
  - `--self-test`: `{"self_test":"PASS","checks":183}`.

## Packages

Windows x64 (CUDA 13.3) and Ubuntu 22.04-compatible Linux x86-64 (CUDA 13.0, `GLIBC 2.34`) archives contain native `sm_86`, `sm_89`, `sm_100`, and `sm_120` executables, plus a source archive, `manifest.json`, and `SHA256SUMS`.

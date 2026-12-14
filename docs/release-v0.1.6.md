# v0.1.6 — Morrison Evidence Fix, Cached Small-Power Graphs & 4-Bit Pattern Batching

## Highlights

1. **Morrison Proof Evidence Preservation Fix (`src/main.cpp`)**:
   - Fixed a bug in `morrison()` where `r.evidence` was omitted on the completed Morrison proof return path, ensuring JSON certificates and result summaries always record complete proof witness metadata.
2. **Cached Small-Power Graphs (`e_sq4 / e_sq8 / e_sq16 / e_sq64`) & 4-Bit Pattern CUDA Graphs (`src/cuda_backend.cu`)**:
   - Pre-captures and reuses small-exponent squaring chains (`e_sq4`, `e_sq8`, `e_sq16`, `e_sq64`) and 4-bit sliding-window pattern CUDA graphs (`g_pat[16]`), cutting host graph-launch overhead across Pocklington, Morrison, and sliding-window modular exponentiation.
3. **Portable Linux (Ubuntu 22.04 CUDA 12.8, `GLIBC 2.34`) & Windows (CUDA 13.3) 4-SM Builds**:
   - Linux x86-64 binaries are compiled in Ubuntu 22.04 with CUDA 12.8 (`max GLIBC_2.34`, static `cudart`/`libstdc++`/`libgcc`, **NVIDIA Driver R570+**, no CUDA Toolkit needed).
   - Windows x64 binaries are compiled with CUDA 13.3 + MSVC (**NVIDIA Driver R580+**, standalone zero-DLL).
   - Native per-SM executables for `sm_86`, `sm_89`, `sm_100`, and `sm_120`.

## Validation

- `--self-test` PASS (**183/183 checks**) on both RTX 4060 Laptop Windows (`sm_89`, CUDA 13.3) and WSL2 Linux (`sm_89`, CUDA 12.8).
- ELF symbol & dependency audit on all 4 Linux binaries (`sm_86/89/100/120`): `max GLIBC_2.34`, zero dynamic `libstdc++`/`libgcc_s`/`libgmp`, exact single-SM cubin verified via `cuobjdump -lelf`.

## Packages

Windows x64 (`cuda13.3.zip`) and Ubuntu 22.04-compatible Linux x86-64 (`cuda12.8.tar.xz`) archives contain native `sm_86`, `sm_89`, `sm_100`, and `sm_120` executables, plus a source archive (`cuda-prime-prover-v0.1.6-source.tar.xz`), `manifest.json`, and `SHA256SUMS`.

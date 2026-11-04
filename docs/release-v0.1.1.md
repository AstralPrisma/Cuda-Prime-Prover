# v0.1.1 — first public release

Cuda Prime Prover evaluates general integer expressions and performs CUDA PRP
tests or supported deterministic primality proofs. It analyzes both N−1 and N+1,
accepts expression-valued prime-factor helpers, and provides explicit algorithm
selection, compact progress, result logs and JSON evidence export.

## Downloads

| Package | Contents |
| --- | --- |
| [Windows x64](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/download/v0.1.1/cudaprimeprover-0.1.1-windows-x86_64-cuda13.3.zip) | Native sm_86, sm_89, sm_100, sm_120 executables |
| [Linux x86-64](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/download/v0.1.1/cudaprimeprover-0.1.1-linux-x86_64-cuda13.3.tar.xz) | Native sm_86, sm_89, sm_100, sm_120 executables; Ubuntu 22.04-compatible build |
| [Source archive](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/download/v0.1.1/cuda-prime-prover-v0.1.1-source.tar.xz) | Source, tests, examples, documentation and licenses |
| [SHA256SUMS](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/download/v0.1.1/SHA256SUMS) / [manifest.json](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/download/v0.1.1/manifest.json) | Archive and binary checksums; build and validation metadata |

Choose the binary matching the GPU. A compatible NVIDIA driver is required;
the Toolkit is needed when building from source. Binary packages also contain
source, examples, documentation and all applicable license notices.

## Performance context

For the maintainer-reported RGFP-P19 comparison, the RTX 5090 completed in
**831.570 s** with `PRIME_ASSUMING_HELPERS`, compared with **5462.85 s** for PFGW
on an **i9-14900HX**. The RTX 4060 figure of **approximately 2700 s** is an
**unfinished-run estimate**, not a completed measurement. The i9 label applies
to all three PFGW comparison rows, not to the GPU hosts.

The current implementation remains slower than PFGW on the two smaller
power-product examples. See [performance](performance.md) for measurements,
conditions, estimates and timing provenance.

## Build and validation

All eight release binaries use CUDA 13.3 (V13.3.33), Boost 1.83 and CCCL 3.3.3.
Windows builds use MSVC 14.51; Linux builds use Ubuntu 22.04/GCC 11.4 and import
system C/C++ runtimes (maximum GLIBC 2.34 and GLIBCXX 3.4.29 symbols).

The exact Windows and Linux sm_89 release binaries each passed 183 native
self-test checks on RTX 4060 Laptop hardware. All eight embedded cubins match
their filename targets and passed non-GPU startup and maintainer-path checks.
The new sm_86, sm_100 and sm_120 binaries are cross-compiled and architecture
checked; they were not run on those GPU generations during this release build.
Earlier source-version sm_120 results used CUDA 12.8 and are documented separately
in [validation](validation.md).

## Scope and license

- Proth, square-root-bound Pocklington/Morrison, strong Miller–Rabin and Fermat.
- No full BLS cube-root/combined criteria, checkpoint/resume or standalone
  certificate verifier in this version.
- `PRP` and `PRIME_ASSUMING_HELPERS` retain their distinct mathematical meanings.
- Project-authored code is MIT. Boost, CCCL, CUDA and compiler-runtime terms
  remain separate and are included/described in the packages.

中文：首次公开发布，源码与原生程序分开管理。新增大候选P19完整5090测试及4060
未完成估算，保留小候选落后于PFGW的对照。三个PFGW基准均为i9-14900HX环境。
发布包内含四种SM版本及校验值，原创代码使用MIT，第三方依赖保留原许可。

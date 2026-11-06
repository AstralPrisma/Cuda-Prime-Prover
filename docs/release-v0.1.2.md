# v0.1.2 — Morrison N+1 correctness and performance

This release fixes the Morrison N+1 execution path and reduces its GPU scheduling and transfer costs. The supported proof theorem remains the conservative square-root-bound Morrison criterion; this is not an implementation of full BLS cube-root or combined criteria.

## Changes

- Keep Lucas U, V and Q^k in Montgomery representation on the device. CUDA Graphs perform each exponent bit; intermediate residues no longer return to the CPU after each modular multiply.
- Use a shared index tree over distinct prime factors. A leaf provides U_((N+1)/q); lifting it by q also provides U_(N+1), avoiding a separate full-length scan.
- Screen sequence parameters correctly for a selected factor 2, expand the cheap parameter search beyond the former 64 small discriminants, and use Q=-1 sequences for N=3 mod4. The ±1 Q^k path skips unnecessary modular multiplications.
- Prepare extra factors and retain successful factors **only within one sequence**. A factor whose gcd equals N is unused; primality is claimed only when the same-sequence certified product F satisfies (F−1)^2>N.
- Implement canonical modular subtraction and modular division by two with parallel carry scans; `--verify` compares the complete Lucas U/V/Q result against the CPU reference.
- Fuse all small NTT stages below 1024 points. Larger NTTs retain the existing fused 1024-point-block implementation.
- Fix stage ETA to use the current stage duration; progress reports the actual Morrison parameter round.

## Completed proof measurements

Development validation on RTX 4060 Laptop under Windows:

| Candidate | bits | Full CUDA proof | Result |
| --- | ---: | ---: | --- |
| `26951!/24341-1` | 357779 | 571.159 s | PRIME, one parameter round |
| `1129*2^1975-1` | 1986 | 0.920 s | PRIME |
| `357!/29-1` | 2513 | 2.666 s | PRIME |
| `93^112*112^93-1` | 1366 | 1.042 s | PRIME |
| `217*78^218-1` | 1378 | 1.089 s | PRIME |

The large case used P=177, Q=-1, D=31333. Independent PFGW N+1/BLS verification returned prime in 493.2794+0.0132 s on i9-14900HX. CPU and GPU checks overlapped in time, so this is implementation context, not an isolated hardware-scaling benchmark.

The table's small Morrison runs preceded the final small-NTT fusion. That follow-up retained PRIME for `357!/29-1 --verify` in 2.184 s. On `3*2^3912+1`, alternating three-run median measurements changed automatic Proth from 0.659 to 0.504 s and forced Pocklington from 0.872 to 0.582 s. This does not imply the same speedup at larger sizes.

Small Pocklington candidates remain slower than PFGW/GWNUM. The measured six-fixture comparison and explanation are in [pocklington-small.md](pocklington-small.md). No further small-candidate optimization is included in this release.

## Validation and downloads

The release provides Windows x64 and Ubuntu 22.04-compatible Linux x86-64 packages, each containing native sm_86, sm_89, sm_100 and sm_120 programs, plus a source archive and checksums.

The independent Lucas API tests cover all U/V/Q components against a separate linear recurrence, composite moduli, negative/nonunit Q, arbitrary starting Pair(k), zero/one/sparse exponents, limb/NTT boundaries and a 357779-bit modulus. Development checks passed 2417 comparisons, 183 arithmetic self-test checks, 20 N−1/helper proof regressions, and eight Morrison integration cases with independent GMP evidence checks.

Exact release binary runtime and architecture coverage is recorded in `manifest.json` and [validation.md](validation.md). Cross-compilation and cubin inspection are not execution on the corresponding GPU. Result semantics (`PRP`, `PRIME_ASSUMING_HELPERS`) are unchanged; JSON exports are result evidence, not a standalone universal certificate.

## 中文

本版主要修复 Morrison 的 Lucas 调度、共享指数、参数搜索及模二除法/进位路径。357779 bit 的 `26951!/24341-1` 已完整证明为 PRIME，耗时571.159秒，只执行一组参数；独立PFGW证明结论一致。小NTT调度也已融合，但不继续扩大本次优化范围。保留平方根界、helper条件证明及现有日志接口；没有增加断点续算或完整BLS。

原创代码仍使用MIT许可；CUDA、CCCL、Boost及编译器运行库条款单独保留。发布包包含源码、示例、文档和第三方许可说明。

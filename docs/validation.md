# Validation / 验证范围

This document distinguishes 0.1.3, 0.1.2 validation, historical 0.1.1 evidence, and build-only architecture coverage. It does not claim exhaustive testing or equivalence to PFGW's complete feature set.

## Version 0.1.3

- Native arithmetic self-test: 183/183 on Windows (RTX 4060 Laptop, sm_89) and WSL2 Linux; the rebuilt binary reports `CudaPrimeProver 0.1.3`.
- `tests/validate.py`: 181/181 independent GMP/SymPy checks against gmpy2 2.3.0 and sympy 1.14.0.
- `tests/test_morrison.py`: 8/8, including independent `gmpy2.lucasu_mod` evidence; `tests/test_proof_chains.py`: 20/20.
- Release benchmarks report SHA-256-identical residues for the 65,536-bit, 262,144-bit, RGFP-P19 and large-GFN workloads versus 0.1.2 on both Windows and WSL2 Linux.
- Physical GPU coverage: RTX 4060 Laptop (sm_89) only.  `sm_86`/`sm_100`/`sm_120` binaries are cross-compiled, cubin-inspected and startup-checked; they were not executed on those GPU generations.
- Build: CUDA 13.3 V13.3.33, Boost 1.86 (Windows build), MSVC 19.51; Linux on Ubuntu 24.04 / GCC 13.3, requiring GLIBC 2.38 and GLIBCXX 3.4.32.  The 0.1.2 Linux packages (GLIBC 2.34) remain the Ubuntu 22.04 option.

## Version 0.1.2

- Independent Lucas API comparison: 2417 complete U/V/Q checks against a separate linear recurrence, including composite moduli, negative/nonunit Q, arbitrary Pair(k), exponent 0/1/odd/even/sparse cases, limb/NTT boundaries, and a 357779-bit modulus.
- Eight Morrison integration cases: four user expressions, two small primes and two composites, with CPU full-pair comparison and independent GMP verification of the exported proof conditions.
- Native arithmetic self-test: 183 checks. N−1/helper proof-flow regression: 20 cases.
- Complete `26951!/24341-1`: PRIME, 357779 bits, P=177,Q=-1,D=31333, one parameter round, 571.159 s in development validation. PFGW independently completed an N+1/BLS proof in 493.2794+0.0132 s.
- Small-NTT fusion: 183 self-tests, 2417 Lucas comparisons and a complete `357!/29-1 --verify` check passed with the fused experimental binary.
- Six small N−1 user fixtures all returned PRIME and their exported witnesses passed independent GMP checks. See [the measured investigation](pocklington-small.md).

The 0.1.2 physical GPU is RTX 4060 Laptop (sm_89). Windows and Linux/WSL runs use the same GPU, not two architectures. New sm_86/sm_100/sm_120 binaries are cross-compiled and architecture inspected; there is no new 0.1.2 physical test on those generations.

The exact Windows sm_89 release executable passed 183 native self-test checks, eight Morrison/GMP integration cases and 20 Pocklington/helper proof cases. The exact Linux sm_89 release executable passed 183 native self-tests and five complete CPU-verified proofs (four Morrison fixtures and one Pocklington fixture). All eight release binaries passed version/help/eval/plan startup checks, embedded-cubin target inspection and maintainer-path scans.

Builds use CUDA 13.3 V13.3.33, Boost 1.83 and CCCL 3.3.3. Windows uses MSVC 14.51 and imports only KERNEL32.dll (CUDA driver loading remains required). Linux uses Ubuntu 22.04.5/GCC 11.4; maximum imported symbol versions are GLIBC 2.34 and GLIBCXX 3.4.29. Binary hashes and runtime coverage are recorded in `manifest.json`.

A separate full-size GMP U_(N+1) calculation did not produce a final result and is not counted as passed. Independent PFGW proof and the completed arithmetic/evidence differential tests are recorded separately.

## Result semantics

- `PRIME` follows a supported deterministic test or proof whose conditions were satisfied.
- `PRIME_ASSUMING_HELPERS` retains the explicit assumption that trusted helper factors are prime.
- `PRP` means the configured probable-prime tests passed. It is not a deterministic proof.
- `UNPROVEN` means the attempted proof did not establish primality; it is not evidence of compositeness.

`--output-cert` saves complete JSON result evidence. No standalone certificate verifier or common external certificate format is implemented. The JSON status, helper policy, and original expression must be kept with the result.

## Historical 0.1.1 arithmetic and functional checks

| Check set | Recorded coverage |
| --- | --- |
| Native self-test | 183 checks; parser precedence/errors, 21 bit widths from 3 to 65,536, modular multiplication, modular powers, repeated squares, pseudoprimes, and Proth/Pocklington/Morrison paths |
| Independent initial validation | 186 GMP/SymPy checks including random expressions, malformed inputs, additional modular powers, 64-bit pseudoprimes, helper policies, RGFP P1–P19 expression values, and complete P1–P7 proofs |
| Fused NTT validation | 17 checks around fused-transform boundaries and on larger moduli, including P19, the million-decimal-digit example, and the 4,194,304-bit limit |
| Structural factor analysis | 29 checks covering products, powers, exact quotients, factorials, primorials, multiplicity propagation, signed helpers, and the two power-product benchmark candidates |
| Proof-flow regression | 20 checks including witness retries, retention of certified factors, helper assumptions, factorial quotients, and `73!+1` |
| Output behavior | 11 CLI checks for compact stdout, full JSON logs/export, existing-file protection, batching, and cumulative elapsed time across stages; large-record writing also checked |

The 4,194,304-bit arithmetic boundary includes the modulus
`(2^2097152-1)*(2^2097152+1)` and the identity `(N−1)^2 mod N = 1`.
For P19, the fused path's `123456789^131071 mod N` was compared with GMP.
For the million-digit generalized Fermat modulus, a dense negative-base case was checked against its exact expected residue. The RTX 5090's previous and fused NTT paths also produced matching GMP-checked results for 32 consecutive squares on both large moduli.

The complete `8670^8671*8671^8672+1` result was independently cross-checked with PFGW, which returned prime. A separate full-length GMP modular-exponentiation verification was stopped after excessive runtime and **was not counted as passed**. This does not replace or invalidate the completed GMP arithmetic differential checks listed above.

## Large examples and timing provenance

The complete integer values of RGFP-P19 and the million-digit generalized Fermat example were independently reconstructed with GMP. These checks establish expression evaluation, not primality by themselves.

For P19, the helper structure satisfies:

```text
N−1 = 2^6 * 3^4 * 23911^2 * P18^2
```

For the million-digit example, `b=8q` gives:

```text
N−1 = 2^24576 * q^8192
```

These factor identities are checked against the actual integer. Trusting a helper does not turn a PRP result for that helper into an independent primality proof.

The later maintainer-supplied P19 record reports a completed RTX 5090 run in **831.570 seconds**, with status `PRIME_ASSUMING_HELPERS`. Its 4060 counterpart of approximately **2700 seconds** is an unfinished-run extrapolation. The earlier automated large-modulus checks and the later complete timing record are separate evidence. See [performance](performance.md) for the full table and CPU-environment clarification.

## Historical hardware coverage (0.1.1 source and earlier development artifacts)

| CUDA target | Physical runtime evidence for this implementation |
| --- | --- |
| `sm_86` | No physical runtime test recorded |
| `sm_89` | RTX 4060 Laptop: Windows and Linux/WSL self-tests and additional checks |
| `sm_100` | No physical runtime test recorded |
| `sm_120` | RTX 5090/Linux: self-tests, complete power-product proofs, large-modulus arithmetic checks, and the separate maintainer-reported P19 run |

Windows and WSL runs on the same 4060 are not two different GPU architectures. Development Windows measurements used CUDA 13.3; development Linux/5090 measurements used CUDA 12.8 on Ubuntu 22.04. Build metadata and validation of the actual uploaded executables belong in the release notes.

**Cross-compilation and embedded-cubin inspection establish a build target, not a successful execution on that GPU.** A newly built artifact using a different toolkit has not inherited binary-level runtime validation merely because it targets the same SM architecture.

## Run checks locally

```bash
./CudaPrimeProver_sm_89 --self-test --quiet
./CudaPrimeProver_sm_89 --expr "2^127-1" --algorithm morrison --verify

mkdir -p validation
python tests/validate.py --exe ./CudaPrimeProver_sm_89 \
  --output validation/independent.json --large
python tests/test_proof_chains.py --exe ./CudaPrimeProver_sm_89 \
  --output validation/proof-chains.json
```

Create the output directory first where required by a test script. The Python suites use `gmpy2` and `sympy`; native self-tests use the compiled CPU reference. `--verify` can add substantial CPU work for large candidates. Tests for fused NTT comparison additionally take a baseline executable as documented by their `--help` output.

## Current limits

Exact integer NTT/CRT avoids floating-point FFT roundoff thresholds within the accepted coefficient range. It does not by itself detect every possible hardware fault or implementation defect. There is no Gerbicz check, checkpoint/resume, full BLS cube-root/combined proof, APRCL, ECPP, or dedicated LLR implementation in this release. The 0.1.2 Lucas path now keeps U/V/Q on the GPU with CUDA Graphs; input/output transfers occur at complete pair-operation boundaries.

The default and maximum integer limit is 4,194,304 bits, including intermediate expression values. Bounded factor discovery and bounded witness searches can return `UNPROVEN` even for a prime. Do not reinterpret `PRP`, conditional proof, or an exhausted proof search as an unconditional prime result.

## 中文摘要

原生自测、GMP/SymPy 差分、结构分解、证明流程和输出文件行为均有相应检查。新增 NTT 路径覆盖了融合边界、大模数以及 4,194,304 bit 上限；两个幂乘积候选完成确定性证明，第二个另经 PFGW 复核。

P19 和百万位样例的整数展开值及因子结构已核对。维护者后来提供了 5090 上 P19 的完整运行结果，状态为 `PRIME_ASSUMING_HELPERS`、耗时 831.570 秒；4060 的约 2700 秒仍是估算。这些记录与短算术测试分开说明，不能互相代替。

实卡覆盖为 sm_89 和 sm_120。sm_86、sm_100 的交叉编译不等于实卡运行验证；新工具链构建出来的二进制也需要单独记录验证范围。当前没有断点续算、完整 BLS 或独立证书验证器，条件证明的 helper 假设始终保留。

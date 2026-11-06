# Cuda Prime Prover

**CUDA probable-prime testing and primality proving for general integer expressions.**

CudaPrimeProver evaluates nested, arbitrary-precision integer expressions, inspects the factor structure of `N−1` and `N+1`, and selects a suitable test. It supports recursive generalized Fermat numbers, power products, factorial and primorial quotients, and ordinary integers without requiring a separate checker for each family.

The intended performance advantage is on **large candidates**. A maintainer-reported RGFP-P19 run completed on an RTX 5090 in **831.570 seconds**, compared with **5462.85 seconds** for PFGW on an i9-14900HX. The CUDA result was `PRIME_ASSUMING_HELPERS`. Smaller candidates in the comparison remain faster with the optimized general-purpose PFGW implementation. See [performance and measurement details](docs/performance.md), including the unfinished 4060 estimate.

Version **0.1.2** fixes and accelerates Morrison N+1 proofs with resident Lucas CUDA Graphs, a shared index tree, improved witness selection, and small-NTT fusion. The 357,779-bit `26951!/24341-1` completed with `PRIME` in **571.159 s**, in one parameter round; independent PFGW N+1 verification completed in **493.293 s**. See [release notes](docs/release-v0.1.2.md) and the [small-candidate investigation](docs/pocklington-small.md). The square-root proof criteria and conditional-helper meanings are unchanged.

[Downloads](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/latest) · [Release notes](docs/release-v0.1.2.md) · [Performance](docs/performance.md) · [Validation](docs/validation.md) · [中文说明](#中文说明)

## Features

- General integer expression parsing: parentheses, powers, exact division, factorials, primorials, and integer functions.
- Automatic `N−1` / `N+1` analysis using both expression structure and the expanded integer.
- Proth, Pocklington, Morrison, strong Miller–Rabin, and Fermat tests, with explicit algorithm selection.
- Signed helper files containing prime factors as integers **or further expressions**.
- Exact integer NTT/CRT and Montgomery arithmetic on CUDA; no floating-point FFT rounding threshold.
- Compact terminal output, cumulative elapsed time, persistent result logs, and JSON evidence export.

## Performance at a glance

Elapsed time in seconds; smaller is faster. The PFGW CPU is **i9-14900HX in all three rows**; GPU hosts differ.

| Candidate | RTX 4060 | RTX 5090 | PFGW, i9-14900HX |
| --- | ---: | ---: | ---: |
| **RGFP-P19** | **≈2700 — unfinished estimate** | **831.570 — completed** | **5462.85** |
| `2385^2386*2386^2387+1` | 10.23 | 6.18 | 0.9464 |
| `8670^8671*8671^8672+1` | 61.63 | 32.31 | 22.0447 |

The completed P19 CUDA result is conditional on the trusted P18 helper (`PRIME_ASSUMING_HELPERS`). Its 4060 estimate assumes similar durations for two long stages and is not a completed measurement. The smaller candidates completed with `PRIME`. These are implementation/platform comparisons, not controlled GPU-only scaling measurements. See [measurement provenance and limits](docs/performance.md).

## Download and quick start

Source belongs in Git; native Windows and Linux executables are distributed through [GitHub Releases](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/latest). Choose the `sm_86`, `sm_89`, `sm_100`, or `sm_120` build matching your GPU. The physical GPU validation coverage is listed in [validation](docs/validation.md).

The examples below assume the chosen executable is in the current directory. Replace `sm_89` with your target. Long inputs are best supplied through `--file`.

Windows:

```powershell
.\CudaPrimeProver_sm_89.exe --expr "2385^2386*2386^2387+1"
.\CudaPrimeProver_sm_89.exe --expr "8670^8671*8671^8672+1" --plan
.\CudaPrimeProver_sm_89.exe --expr "73!+1" --algorithm pocklington --output-cert result.json
```

Linux:

```bash
./CudaPrimeProver_sm_89 --expr "3*2^30+1"
./CudaPrimeProver_sm_89 --expr "2^127-1" --algorithm morrison --verify
./CudaPrimeProver_sm_89 --file examples/rgfp-p19.txt --eval
```

`--file` reads one complete expression, including physical line continuations. `--batch` reads one expression per line; blank lines and lines beginning with `;` are skipped. `--help` lists the CLI options.

## Expression syntax

Input is plain integer-expression text. The parser covers a broad range of forms, but does not implement PFGW's scripting language, variables, floating-point arithmetic, or implicit multiplication.

| Syntax | Meaning |
| --- | --- |
| Decimal integers, `0x...` | Arbitrary-precision integer literals, subject to configured limits |
| `(...)`, unary `+` / `-` | Grouping and signs |
| `+`, `-`, `*` | Integer arithmetic |
| `/` | Exact division; `10/3` is rejected |
| `%` | Nonnegative remainder with a positive modulus |
| `^` | Right-associative power: `2^3^2 = 512` |
| `n!` | Factorial |
| `n#` | Product of all primes at most `n`; `11# = 2310` |
| `abs(x)`, `gcd(a,b)`, `lcm(a,b)`, `pow(a,b)` | Integer functions |

Postfix `!` / `#` bind before powers; powers bind before unary signs, followed by multiplication/division/remainder and then addition/subtraction. Thus `-2^2 = -4`. Negative exponents are rejected; `0^0` is defined as `1`.

Examples of accepted forms:

```text
(10^1000-1)/9
26951!/1427+1
29#/19+1
8670^8671*8671^8672+1
(60*((2*((96*((10*((2*((2*1)^2+1))^2+1))^2+1))^2+1))^2+1))^2+1
```

The [examples directory](examples) includes a complete RGFP-P19 expression and a million-decimal-digit generalized Fermat candidate. Parsing an expression does not establish its primality.

A backslash at a physical line ending joins the next line; a Markdown-escaped pair of backslashes is also accepted:

```text
123456789\
012345678 + 1
```

This evaluates `123456789012345678+1`. Ordinary whitespace does not join separate numeric tokens: `123 456` is an error. Do not include Markdown tables or HTML around the expression.

Current limits include intermediate values: 4,194,304 bits per integer, 1 MiB per expression, 512 nesting levels, 64 MiB of accumulated integer data in the expression tree, factorial/primorial arguments at most 1,000,000, and exponents at most `2^32−1`. `--max-bits` can lower the integer limit. Inputs exceeding a limit are rejected rather than truncated.

## Algorithm selection and result meanings

`--algorithm auto` is the default. `--plan` displays the analysis without starting a long modular-exponentiation test. Analysis first extracts factor multiplicities from powers, products, exact quotients, factorials, and primorials, then checks them against the full integer. Bounded trial division and limited square checks supplement this structural analysis; there is no unbounded ECM/NFS factoring stage.

| Algorithm | Applicable condition / behavior |
| --- | --- |
| `proth` | `N=k*2^s+1`, odd `k<2^s`; proves primality with a suitable witness |
| `pocklington` | Known prime-factor part `F` of `N−1` satisfies `F²>N`, followed by the required modular-power and gcd tests |
| `morrison` | Known prime-factor part `F` of `N+1` satisfies `(F−1)²>N`, followed by Lucas-sequence and gcd tests |
| `mr` | Strong Miller–Rabin; defaults to bases `2,3,5` above 64 bits; uses a deterministic seven-base set within the uint64 range |
| `fermat` | Fermat test using the configured bases; passing alone gives a PRP result |
| `prove` | Attempts a proof; a larger candidate that only passes PRP checks is reported as `UNPROVEN` |

Use `--algorithm` to override automatic selection. Small-input and small-factor checks may finish before the requested large-number algorithm. Insufficient proof conditions produce `UNPROVEN`, not a compositeness claim. `--bases` selects the PRP bases.

Automatic selection uses proof thresholds and a heuristic cost estimate. The current implementation does not include full BLS cube-root/combined criteria, APRCL, ECPP, or a dedicated LLR implementation.

| Status | Interpretation |
| --- | --- |
| `PRIME` | A supported deterministic proof/test completed |
| `PRIME_ASSUMING_HELPERS` | The proof completed conditional on explicitly trusted helper factors being prime |
| `PRP` | The configured probable-prime tests passed; this is not a primality proof |
| `COMPOSITE` / `NOT_PRIME` | A factor, witness, or elementary check established that the input is not prime |
| `UNPROVEN` | The attempted proof did not establish primality |

`--analysis-budget-ms` defaults to 2000 per side for discovering unknown factors. It is checked between integer operations. Expression evaluation, required helper validation, complete structural factoring, and primality proofs themselves are outside this discovery budget.

## Prime-factor helpers

A helper file has one signed factor expression per line. A space is required after the sign; `;` introduces a comment line.

```text
; Known prime factors of the candidate's neighbors
- <prime factor expression dividing N-1>
+ <prime factor expression dividing N+1>
```

Helpers are parsed on input using the same expression grammar. Divisibility checks and the selected trust/prove policy apply when N−1/N+1 analysis uses them. Small-input shortcuts and explicit MR/Fermat tests may finish without using helpers. The program extracts the available multiplicity of factors it uses. A recursive expression can therefore supply P18 as a helper for P19 without expanding a million-bit factor manually.

```bash
./CudaPrimeProver_sm_89 --file examples/rgfp-p19.txt \
  --factors examples/rgfp-p19.factors.txt --trust-helpers --plan
```

- `--trust-helpers` uses factors you have independently established as prime. A conclusion depending on them retains the status `PRIME_ASSUMING_HELPERS`.
- `--prove-helpers` recursively attempts to prove the helpers. A helper that cannot be proved is not counted toward the usable proven factor part.
- Without either option, larger helpers remain factorization hints. Factors within the uint64 range are tested deterministically. The two options are mutually exclusive.

`--factors` and `--factor-file` are aliases. Files are limited to 4 MiB and 4096 lines. A helper may be written as a decimal/hexadecimal integer or a nested expression. When N−1/N+1 analysis uses a helper, wrong signs, nondivisors, and deterministically identified composite uint64 helpers are rejected.

## Progress, logs, and evidence export

The default terminal result is a compact summary. The complete JSON result is appended to `logs/CudaPrimeProver.log` under the **current working directory**. `--log FILE` changes that location; `--json` also prints the full result to stdout.

`--output-cert FILE` creates a separate evidence file containing the expression, factors, witnesses, status, and elapsed time. A single-candidate run produces one JSON object; batch output is JSONL. Existing files are preserved and the output location is checked before calculation. An interrupted run can leave an empty reserved output file.

Despite the option name, this export is the program's **JSON result-evidence format**. It is not a universal certificate format and no standalone certificate verifier is included. Exporting a conditional result does not prove the helper factors.

Progress includes a phase name, cumulative candidate `elapsed` time, and the current `stage ETA`. Moving to another modular-power stage does not reset cumulative elapsed time. `--progress-interval SECONDS` defaults to 5; `--quiet` suppresses progress but keeps the final summary.

Exit codes: `0` completed/passed operation, `1` composite or not prime, `2` error/interruption, `3` unproven. Read the status field to distinguish `PRIME`, conditional proof, and `PRP`; exit code 0 alone does not assert primality.

## Arithmetic, verification, and builds

The CUDA backend uses 16-bit digits, two integer NTT primes, exact CRT reconstruction, parallel carry handling, and Montgomery reduction. It checks the supported coefficient bound against the CRT range. Fixed-modulus transforms are cached; modular exponentiation and Lucas-pair operations keep residues on the device and use CUDA Graphs. Small NTTs below 1024 points are fully fused; larger transforms fuse the first ten stages within 1024-point blocks.

`--verify` compares full modular powers and all three Lucas U/V/Q components with the Boost CPU reference and can be expensive. `--backend cpu` is a reference backend, not a substitute for an optimized PFGW/GWNUM implementation. There is currently no checkpoint/resume or Gerbicz error check. See [validation scope](docs/validation.md).

Build prerequisites: a suitable NVIDIA CUDA Toolkit, a supported x64 host compiler, and Boost headers version 1.83 or newer.

```bat
rem In an x64 MSVC developer environment
set BOOST_ROOT=C:\Libraries\boost_1_83_0
scripts\build-windows.bat build\windows sm_89
```

```bash
BOOST_ROOT=/opt/boost_1_83_0 ./scripts/build-linux.sh build/linux sm_89
```

With no architecture arguments, the scripts build `sm_86`, `sm_89`, `sm_100`, and `sm_120`. Set `NVCC` when needed. Windows uses relative Boost includes and requires Boost and the source tree on the same drive. For Linux binaries intended to run on Ubuntu 22.04, build in a compatible environment; a newer distribution can introduce newer glibc/libstdc++ requirements.

Run `--self-test` on a GPU matching the selected build. Python validation tools require `gmpy2` and `sympy`; the native program does not require Python. A successful build or cubin inspection is not runtime validation on that GPU generation.

## 中文说明

Cuda Prime Prover 是面向通用整数表达式的 CUDA PRP 检验与素性证明程序。它能处理嵌套 RGFP、广义费马数、幂乘积、阶乘/素数阶乘商及普通大整数，并同时分析表达式结构与展开后的 `N−1`、`N+1`，自动选择 Proth、Pocklington、Morrison 或 PRP 检验，也可以手动指定算法。

**速度优势主要在较大的候选上体现。** 维护者提供的 RGFP-P19 结果中，5090 完成耗时为 **831.570 秒**，i9-14900HX 上的 PFGW 对照为 **5462.85 秒**。4060 的约 **2700 秒**是根据未完成运行推算的估计值。两个较小候选上，当前实现仍慢于通用 PFGW；完整数据和测试边界见[性能说明](docs/performance.md)。三项 PFGW 对照都使用 i9-14900HX，GPU 测试主机的 CPU 不作这一统一标注。

解析器支持 `+ - * / % ^ ! #`、任意精度整数、括号以及 `abs/gcd/lcm/pow`。除法必须整除，幂为右结合，`n#` 表示所有不超过 n 的素数的乘积。当前上限为 4,194,304 bit，包含中间值。表达式覆盖广泛，但没有实现 PFGW 的脚本语言或全部表达式扩展。

通过 `--plan` 查看算法选择依据。`--factors FILE` 的每行采用 `- 因子表达式` 或 `+ 因子表达式`，分别表示 `N−1`、`N+1` 的质因子；大因子可继续用嵌套表达式表示。`--trust-helpers` 显式采用已经独立证明的质数，结果保留 `PRIME_ASSUMING_HELPERS`；`--prove-helpers` 则尝试递归证明。`PRP` 仅表示概率素性检验通过。

默认终端输出简短摘要，完整结果写入当前目录的 `logs/CudaPrimeProver.log`。`--output-cert FILE` 单独导出完整 JSON 证据，已有文件不覆盖；`--json` 可恢复完整标准输出。进度包含累计运行时间和当前阶段 ETA。此版本尚无完整 BLS、断点续算或独立证书验证器。

## License

Original project code is distributed under the [MIT License](LICENSE). Third-party dependencies retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

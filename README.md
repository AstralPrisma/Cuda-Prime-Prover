# Cuda Prime Prover

**CUDA probable-prime testing and primality proving for general integer expressions.**

CudaPrimeProver evaluates nested, arbitrary-precision integer expressions, inspects the factor structure of `N−1` and `N+1`, and selects a suitable test. It supports recursive generalized Fermat numbers, power products, factorial and primorial quotients, and ordinary integers without requiring a separate checker for each family.

The intended performance advantage is on **large candidates**. Version 0.1.3 reduces a square at the 2.02-million-bit RGFP-P19 modulus on an RTX 4060 Laptop from **7.714 ms to 0.107 ms**, and the 226,880-bit power-product proof from **61.63 s to 8.5–9.1 s**. PFGW remains faster on small candidates and on the tested CPU. See [performance and measurement details](docs/performance.md).

Version **0.1.3** rewrites the CUDA backend around a 2.5-convolution half-length redundant Montgomery REDC and a hybrid `{1, 3, 5, 6} × 2^s` two-prime NTT, accelerates setup and small-base powers on the GPU, adds a sliding-window exponentiation path and a Montgomery-ladder Morrison with a Q=+1 preference, and removes the CPU O(n²) parsing and hex-formatting paths. See [release notes](docs/release-v0.1.3.md). The square-root proof criteria and conditional-helper meanings are unchanged.

Version **0.1.4** fixes the Morrison N+1 branch stall on large factorial quotients. Lucas buffers stay resident on the GPU, the `(U,V,Q)` double-add chain uses half-scaled NTT inputs instead of a CPU modular inverse, a small-exponent graph fast path reuses the captured graphs, and a GPU product-tree coprime check replaces per-factor CPU GCDs. `26951!/24341-1` (357,779 bits) now returns `PRIME` in **65.432 s** on an RTX 4060 Laptop, with the 552 branch calls taking 14.6 s and the 277 leaf checks 1.4 s. See [release notes](docs/release-v0.1.4.md).

Version **0.1.5** adds a 3-pass fused mixed-radix top-group NTT, zero-bank-conflict `SWIZ64` coalesced carry kernels, and unified **CUDA 13** builds (Windows CUDA 13.3 + Ubuntu 22.04 CUDA 13.0, **NVIDIA Driver R580+ required**). On an RTX 5090, 1M-digit GFN16 (`1814570323033282^65536+1`) squaring speeds up by **+31.9%** (`0.0641 → 0.0486 ms/sq`). See [release notes](docs/release-v0.1.5.md).

Version **2.1.0** adds **BLS75 cubic-root deterministic primality proofs** for `33.33%–50%` factored `N-1` (**Theorem 5**, `--algorithm bls5`) and `N+1` (**Theorem 17/19**, `--algorithm bls17`/`bls19`, checking both `k=0` and `k=-1` signed discriminants), **additive AST common-factor extraction** (extracting `10^162894` from `10^325798+31622522613*10^162894+1` in 0.08 s and proving the 325,799-digit palindromic prime end-to-end on GPU), `fast_isqrt()`, and expands `--self-test` to **381/381 PASS** (plus `tests/test_bls75_cubic.py` 52/52 PASS, 0 spill/LOCAL/STACK across all 10 release binaries). See [release notes](docs/release-v2.1.0.md).

Version **2.0.0** is a full two-round Roofline/SASS/LOO architectural overhaul: **Balanced-Signed 2.5-Conv** (`g<=23, s<=21`, 2x CRT capacity, `-25%` NTT length at 4M bits, 188M-bit ceiling), **pure 2.0-mont/bit Morrison V-ladder** + **1.0-mont/bit trailing-zero squaring** + fused Lucas subtract + adaptive reserve (`26951!/24341-1` drops from `>120 s` timeout to **`19.70 s`**, **25x** faster than PFGW), **BLS Combined `N-1`/`N+1`** (`--algorithm bls`), **Huffman product trees**, **GPU-resident Miller-Rabin** (`>10x`), 0-`divq` 2-tier host NTT + guard-bit-contracted Newton `divmod`/`pow2_mod` (`>10,000x` `--eval` on Windows zero-GMP), and **0 spill / 0 CALL / 0 compute-sanitizer errors** across all 386 compiled kernels on `sm_86/89/100/120` (**343/343** `--self-test` PASS). See [release notes](docs/release-v2.0.0.md).

Version **0.1.7** adds zero-DIF cached forward-NTT squaring for Morrison/Lucas ladders (+9.4% Morrison), coalesced spectrum loads (+14.8% Pocklington), `sm_count >= 80`-gated RTX 4090/5090 saturation, 4M-limb CPU NTT + `O(D log^2 D)` decimal parsing, and fixes `g >= 22` shift UB. See [release notes](docs/release-v2.0.0.md).

Version **0.1.6** fixes missing `r.evidence` recording in Morrison proof results, caches small-power squaring graphs (`e_sq4/8/16/64`) alongside 4-bit pattern CUDA graphs, and ships portable 4-SM builds for Windows x64 (CUDA 13.3, R580+) and Ubuntu 22.04 Linux x86-64 (CUDA 12.8, `GLIBC 2.34`, static `cudart`/`libstdc++`/`libgcc`, R570+). See [release notes](docs/release-v0.1.6.md).

[Downloads](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/latest) · [Release notes](docs/release-v2.1.0.md) · [Performance](docs/performance.md) · [Validation](docs/validation.md) · [中文说明](#中文说明)

## Features

- General integer expression parsing: parentheses, powers, exact division, factorials, primorials, and integer functions.
- Automatic `N−1` / `N+1` analysis using both expression structure and the expanded integer.
- Proth, Pocklington, Morrison, BLS75 combined (`N−1`/`N+1`) and cubic-root (Theorems 5, 17/19), strong Miller–Rabin, and Fermat tests, with explicit algorithm selection.
- Signed helper files containing prime factors as integers **or further expressions**.
- Exact integer NTT/CRT and Montgomery-fold arithmetic on CUDA; no floating-point FFT rounding threshold.
- Compact terminal output, cumulative elapsed time, persistent result logs, and JSON evidence export.

## Performance at a glance

Elapsed time in seconds; smaller is faster. GPU timings use an RTX 4060 Laptop (24 MB L2, CUDA 13.3); the PFGW CPU is an i9-14900HX.

| Candidate | bits | Workload | RTX 4060, 0.1.4 | PFGW, i9-14900HX |
| --- | ---: | --- | ---: | ---: |
| **RGFP-P19** | 2,019,977 | square / full proof | 0.107 ms / ≈240 s estimate | 5462.85 |
| `2385^2386*2386^2387+1` | 53,554 | complete proof | 1.56–1.69 | 0.9464 |
| `8670^8671*8671^8672+1` | 226,880 | complete proof | 8.50–9.09 | 22.0447 |
| `2^4253-1` | 4,253 | Morrison complete proof | 0.275 | — |
| `26951!/24341-1` | 357,779 | Morrison N+1 complete proof | 65.432 | — |

The P19 result is conditional on the trusted P18 helper (`PRIME_ASSUMING_HELPERS`); its 4060 full-proof figure is an estimate from the measured square rate, not a completed run. The two power-product proofs returned `PRIME`. These are implementation/platform comparisons, not controlled GPU-only scaling measurements. A pre-0.1.3 RTX 5090 P19 run completed in 831.570 s. See [measurement provenance and limits](docs/performance.md).

## Download and quick start

Source belongs in Git; native Windows and Linux executables are distributed through [GitHub Releases](https://github.com/AstralPrisma/Cuda-Prime-Prover/releases/latest). Choose the `sm_86`, `sm_89`, `sm_100`, or `sm_120` build matching your GPU. The physical GPU validation coverage is listed in [validation](docs/validation.md).

The 0.1.5 Linux binaries are built on Ubuntu 22.04 with CUDA 13.0 and require only GLIBC 2.34 (static CUDA runtime, libstdc++, and libgcc). Windows builds use CUDA 13.3. **Both Windows and Linux prebuilt binaries require NVIDIA Driver R580 or newer** (no CUDA Toolkit required).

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
| `bls` | Combined `N−1`/`N+1` BLS75 test when `lcm(F₁, F₂)² > N` |
| `bls5` | BLS75 Theorem 5 (`N−1` cubic, `33.33%–50%` factored): even `F₁`, `gcd(F₁, R₁)=1`, cubic bound & signed `r²−8s` non-square |
| `bls17` / `bls19` | BLS75 Theorem 17/19 (`N+1` cubic, `33.33%–50%` factored): even `F₂≥4`, `gcd(F₂, R₂)=1`, two-branch cubic bound & dual `k=0`/`k=-1` discriminants non-square |
| `mr` | Strong Miller–Rabin; defaults to bases `2,3,5` above 64 bits; uses a deterministic seven-base set within the uint64 range |
| `fermat` | Fermat test using the configured bases; passing alone gives a PRP result |
| `prove` | Attempts a proof; a larger candidate that only passes PRP checks is reported as `UNPROVEN` |

Use `--algorithm` to override automatic selection. Small-input and small-factor checks may finish before the requested large-number algorithm. Insufficient proof conditions produce `UNPROVEN`, not a compositeness claim. `--bases` selects the PRP bases.

Automatic selection uses proof thresholds and a heuristic cost estimate. The current implementation includes Proth, Pocklington, Morrison, and BLS75 combined + cubic-root (Theorems 5, 17/19) criteria, but does not include APRCL, ECPP, or a dedicated LLR implementation.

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

The CUDA backend uses a hybrid `{1, 3, 5, 6} × 2^s` two-prime NTT and a 2.5-convolution half-length redundant Montgomery REDC. It keeps the redundant invariant `0 ≤ X < 2N` and reconstructs the quotient with a half-length cyclic convolution modulo `R−1`, so the reduction has no CUB scan, no single-thread compare-and-subtract, and no conditional subtraction. `N'` and `R² mod N` are derived on the GPU; modular exponentiation folds small bases into the first convolution, uses a 4/5/6-bit sliding window for large bases, and caches transforms of `N'` and `N`. Morrison uses a Montgomery ladder that shares the `V0`/`V1` forward transform and reaches 2 `mont()` per bit when `Q = ±1`.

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

**速度优势主要在较大的候选上体现。** 0.1.3 在 RTX 4060 Laptop 上把 202 万位 RGFP-P19 模数的单次平方从 **7.714 ms** 降到 **0.107 ms**，227 万位幂乘积完整证明从 **61.63 秒**降到约 **8.5–9.1 秒**。按实测平方速率推算，P19 完整证明在 4060 上约需 4 分钟（估计值，未完整跑完）。较小的候选上仍慢于通用 PFGW；完整数据和测试边界见[性能说明](docs/performance.md)。PFGW 对照使用 i9-14900HX；0.1.3 之前 RTX 5090 的 P19 完整证明为 831.570 秒。

**0.1.4 修复大阶乘商 Morrison N+1 分支卡死。** Lucas 缓冲区改为 GPU 常驻，`(U,V,Q)` 双加链使用半缩放 NTT 输入而不再做 CPU 模逆；小指数走预捕获图快路径；`morrison()`/`pocklington()` 的逐因子 CPU GCD 改为 GPU 乘积树互素检测。`26951!/24341-1`（357,779 位）在 RTX 4060 Laptop 上以 **65.432 秒**返回 `PRIME`，552 次分支调用耗时 14.6 秒、277 次叶节点检查耗时 1.4 秒。

解析器支持 `+ - * / % ^ ! #`、任意精度整数、括号以及 `abs/gcd/lcm/pow`。除法必须整除，幂为右结合，`n#` 表示所有不超过 n 的素数的乘积。当前上限为 4,194,304 bit，包含中间值。表达式覆盖广泛，但没有实现 PFGW 的脚本语言或全部表达式扩展。

通过 `--plan` 查看算法选择依据。`--factors FILE` 的每行采用 `- 因子表达式` 或 `+ 因子表达式`，分别表示 `N−1`、`N+1` 的质因子；大因子可继续用嵌套表达式表示。`--trust-helpers` 显式采用已经独立证明的质数，结果保留 `PRIME_ASSUMING_HELPERS`；`--prove-helpers` 则尝试递归证明。`PRP` 仅表示概率素性检验通过。

默认终端输出简短摘要，完整结果写入当前目录的 `logs/CudaPrimeProver.log`。`--output-cert FILE` 单独导出完整 JSON 证据，已有文件不覆盖；`--json` 可恢复完整标准输出。进度包含累计运行时间和当前阶段 ETA。2.1.0 已补齐 BLS75 联合及立方根（Theorem 5 / 17 / 19）确定性证明与加减表达式公因式提取；暂不含 APRCL/ECPP、断点续算或独立证书验证器。

## License

Original project code is distributed under the [MIT License](LICENSE). Third-party dependencies retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

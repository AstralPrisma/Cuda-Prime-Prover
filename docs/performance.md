# Performance / 性能说明

Cuda Prime Prover targets large candidates whose repeated modular arithmetic can benefit from CUDA. The RGFP-P19 result below demonstrates that use case. Smaller inputs remain substantially faster with optimized PFGW/GWNUM on the tested CPU. There is no fixed bit-size threshold that guarantees a CUDA advantage across all forms, algorithms, GPUs, and hosts.

Cuda Prime Prover 面向能够摊薄 GPU 调度与初始化成本的大候选。下表的 RGFP-P19 展示了这一使用场景；较小候选在本次对照中仍由 PFGW/GWNUM 更快。不能据此给出适用于所有数型和设备的固定性能分界线。

## 0.1.3 backend

Version 0.1.3 replaces the 16-bit-limb radix-2 pipeline with a hybrid
`{1, 3, 5, 6} × 2^s` two-prime NTT and a 2.5-convolution half-length redundant
Montgomery REDC.  Setup runs on the GPU, small-base powers fold the base into
the first convolution, and Morrison uses a Montgomery ladder.  The CPU parser
and hex formatter use linear-time conversion.

RTX 4060 Laptop, Windows 11, CUDA 13.3, CPU idle:

| Workload / 工作负载 | bits | 0.1.2 | 0.1.3 | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `2385^2386*2386^2387+1`, complete proof | 53,554 | 7.80 s | 1.56–1.69 s | 4.6–5.0× |
| `8670^8671*8671^8672+1`, complete proof | 226,880 | 61.63 s | 8.50–9.09 s | 6.8–7.3× |
| Morrison `2^4253-1`, complete proof | 4,253 | 1.18 s | 0.275 s | 4.3× |
| `2^65536-159`, square | 65,536 | 0.0917 ms | 0.0353 ms | 2.59× |
| `2^262144-159`, square | 262,144 | 0.1628 ms | 0.0440 ms | 3.70× |
| RGFP-P19, setup / square | 2,019,977 | 18.59 s / 7.714 ms | 0.182 s / 0.107 ms | 102× / 72.0× |
| large-GFN, setup / square | 3,321,925 | 50.17 s / 18.307 ms | 0.556 s / 0.179 ms | 90.2× / 102.2× |

The complete-proof rows are single runs; the 53,554-bit row is a range over
repeated runs.  P19 and large-GFN complete proofs were not rerun on 0.1.3.
From the measured 0.107 ms/square, the P19 complete proof is estimated at about
four minutes on this laptop; that is an extrapolation, not a completed timing.
The 831.570 s RTX 5090 P19 run in the table below predates 0.1.3.

0.1.3 在 RTX 4060 Laptop 上把 202 万位 P19 模平方从 7.714 ms 降到 0.107 ms，
227 万位幂乘积完整证明从 61.63 秒降到 8.50–9.09 秒。P19 完整证明约 4 分钟是
按实测平方速率推算的估计值，未完整跑完；下表 5090 的 831.570 秒早于 0.1.3。

## Complete tests and an explicitly marked estimate

| Candidate / 候选 | Size / 位数 | RTX 4060 | RTX 5090 | PFGW, i9-14900HX |
| --- | --- | ---: | ---: | ---: |
| **RGFP-P19** | **2,019,977 bit; 608,074 decimal digits** | **≈2700 s — estimate, unfinished** | **831.570 s — completed** | **5462.85 s** |
| `2385^2386*2386^2387+1` | 53,554 bit | 10.23 s | 6.181909053 s | 0.9464 s |
| `8670^8671*8671^8672+1` | 226,880 bit | 61.63 s | 32.312109373 s | 22.0447 s |

**All three PFGW CPU references use an Intel Core i9-14900HX. This CPU label applies to the PFGW column, not to every GPU test host.** The GPU runs use their respective host CPUs.

三项 PFGW CPU 对照统一使用 **i9-14900HX**。GPU 列使用各自测试主机的 CPU，不能把 5090 测试主机也标注成 i9-14900HX。

### RGFP-P19: reported large-candidate result

The P19 figures were supplied by the maintainer after the initial development tests:

- The RTX 5090 run completed with the displayed final result `PRIME_ASSUMING_HELPERS` and total time **831.570 s**. It used P18 as an explicitly trusted prime-factor helper. The conditional status is retained here.
- The RTX 4060 figure of **approximately 2700 s** was extrapolated from an unfinished run, assuming similar time for its two long modular-power stages. It is **not a completed timing**, and does not include a separately measured final outcome.
- The PFGW reference is **5462.85 s** on the stated i9-14900HX CPU.

For these reported runs, the PFGW/5090 elapsed-time ratio is approximately **6.57×**. The corresponding 4060 ratio would be about **2.02×**, but remains an estimate until a complete run is recorded. These are elapsed-time comparisons between implementations and platforms, not measurements of GPU-only hardware scaling.

P19 数据来自维护者补充的运行记录：5090 已完成，输出为依赖 P18 helper 的 `PRIME_ASSUMING_HELPERS`；4060 约 2700 秒仍是未跑完的推算。按这些数据，PFGW/5090 耗时比约为 **6.57 倍**，PFGW/4060 的估算比约为 **2.02 倍**。后者不能作为已完成测试的结论。

The example inputs are [RGFP-P19](../examples/rgfp-p19.txt) and its [P18 helper file](../examples/rgfp-p19.factors.txt). These inputs and timing records are not an independent proof of the helper's primality.

### Smaller candidates: measured limits

The two power-product CUDA timings come from the 0.1.1 development checks. All four CUDA runs in those rows completed with `PRIME`. The PFGW values were supplied by the maintainer and include the two reported timing components: `0.9424 + 0.0040` and `22.0439 + 0.0008` seconds. A separate development recheck of the second candidate with PFGW also returned prime, in approximately 22.65 seconds.

The current CUDA backend remains slower on these candidates, including on the RTX 5090. Launch overhead, multiple transforms per modular operation, and the implementation's general Montgomery reduction path still matter. A faster GPU alone does not remove these costs. The change from the earlier `PRP` result on the second candidate to `PRIME` was a factor-analysis/algorithm-selection fix; it must not be presented as a like-for-like performance speedup.

两个幂乘积候选的 CUDA 数据来自 0.1.1 开发验收，均完成并输出 `PRIME`。PFGW 对照包括其输出中的两部分时间。第二个候选此前因结构因子提取不足而退回三底数 MR；修复后能够确定性证明，这一功能改正不能直接当作同算法加速倍率。

## Same-device NTT comparison

This comparison holds the RTX 5090 host and the updated proof-selection logic fixed, and changes the NTT implementation:

| Workload / 工作负载 | Previous NTT | Fused NTT |
| --- | ---: | ---: |
| 53,554-bit complete proof | 10.024486935 s | 6.181909053 s |
| 226,880-bit complete proof | 50.635930173 s | 32.312109373 s |
| P19 modulus, 32 consecutive squares: kernel average | 0.334303 ms/square | 0.243679 ms/square |
| 1,000,000-decimal-digit modulus, 32 consecutive squares: kernel average | 0.555090 ms/square | 0.420688 ms/square |

The fused path combines the first ten NTT stages in each 1024-point block and uses compile-time modulus constants. The full-proof improvement in this same-device comparison is approximately 1.62× and 1.57×. The baseline here already uses the updated algorithm-selection logic; it is not the entire original 0.1.0 program.

Kernel-only square timings exclude initialization and residue import/export. They are short repeated-arithmetic measurements, **not complete PRP or primality-proof times**. Both NTT paths' large-modulus residues matched independent GMP results. The later maintainer-reported 831.570-second P19 run in the first table is a separate complete run.

此表是在同一 5090 上，仅替换 NTT 内核的对照；完整证明约加快 1.62 倍和 1.57 倍。后两行是连续平方的核心均值，不含初始化及余数转换，不能代替完整证明耗时。它们与上方后来补充的 831.570 秒 P19 完整运行是不同记录。

## Test environments and interpretation

- Development RTX 4060 tests used an RTX 4060 Laptop GPU under Windows, with CUDA 13.3, MSVC, and Boost 1.83.
- Development RTX 5090 tests used Linux/Ubuntu 22.04, CUDA 12.8, GCC 11.4, Boost 1.83, and NVIDIA driver 595.84. Competing computation was safely paused for the measurements and restored afterward.
- GPU hosts, operating systems, compilers, drivers, and reduction implementations differ. The later P19 figures are maintainer-reported additions, not a newly controlled cross-platform experiment.
- Timings are individual runs, not a statistical benchmark with confidence intervals. Release builds may use a different toolkit from these development measurements.
- Result semantics differ where helpers are trusted: `PRIME_ASSUMING_HELPERS` is conditional, while the two smaller CUDA examples returned `PRIME`.

测试环境、构建工具链和算法不同，以上数据应作为实际使用参考，不应解释成单一硬件因素的因果倍率。4060 的 P19 估算、5090 的已完成记录、短连续平方测试和完整证明已分别标注。

## Reproduce

Use the executable matching the GPU and record its version, architecture, driver, host CPU, toolkit, algorithm, bases, and helper policy.

```bash
./CudaPrimeProver_sm_89 --expr "8670^8671*8671^8672+1" \
  --output-cert power-product.json

./CudaPrimeProver_sm_120 --file examples/rgfp-p19.txt \
  --factors examples/rgfp-p19.factors.txt --trust-helpers \
  --algorithm pocklington --output-cert p19.json

./CudaPrimeProver_sm_120 --file examples/rgfp-p19.txt \
  --benchmark --iterations 32
```

The P19 proof command starts a long calculation and has no checkpoint/resume support. The square benchmark starts from `N//3`; `setup_seconds`, `ms_per_square`, and `core_ms_per_square` describe different portions of its runtime. Record the complete result rather than inferring a finished test from a stage ETA.

# Small-candidate Pocklington investigation / 小候选性能调查

Measured on RTX 4060 Laptop and i9-14900HX, Windows, CUDA 13.3. These are complete proof times reported by each program, excluding process-launch overhead. PFGW 4.1.9 uses GWNUM 31.6. Individual runs are not confidence intervals.

## Complete user fixtures

| Candidate | bits | CUDA automatic mode, s | PFGW N−1, s |
| --- | ---: | ---: | ---: |
| `2385^2386*2386^2387+1` | 53554 | 10.8969 | 0.9981 |
| `740^2301*2301^740+1` | 30197 | 6.0569 | 0.3296 |
| `5^12948*12948^5+1` | 30133 | 16.2601 | 1.0271 |
| `188^3688*3688^188+1` | 30089 | 5.6087 | 0.3295 |
| `3*2^3912+1` | 3914 | 0.6578 (Proth) | 0.0057 |
| `2337*38^2338+1` | 12281 | 2.5136 | 0.0332 |

All candidates returned PRIME. The independent GMP reconstruction of each exported Pocklington witness also passed. For `3*2^3912+1`, forcing CUDA Pocklington took 0.8318 s; automatic mode correctly uses Proth. PFGW's subprocess wall time for this very small input was 0.0629 s, compared with the reported 0.0057 s arithmetic/proof time; do not mix startup-inclusive and startup-exclusive columns.

PFGW and this implementation chose the same successful bases: 7, 23, 29, 3, 11, 11. The `5^12948*12948^5+1` case tried 17, 19, then 29 in PFGW; successful CUDA witness is also 29. Retry work is relevant to the absolute time of that fixture, but does not explain the general performance gap.

## What dominates

The two previously reported fixtures have roots of 53538 and 226866 exponent bits. Tree branches and the final Fermat check add fewer than 0.05% of the modular operations. Expression/factor analysis and device initialization are small compared with a 10–64 s proof: initialization was approximately 0.12–0.24 s in those two benchmark samples.

The current exact Montgomery backend uses three complete integer convolutions per modular operation:

- one modular square: three forward and three inverse **dual-prime** NTTs;
- one modular multiply: four forward and three inverse dual-prime NTTs;
- each convolution additionally performs CRT reconstruction, carry preparation and scans; Montgomery reduction adds its own carry/compare/subtraction phases.

At 53554 bits, a square graph contains 60 kernel nodes and a multiply graph 65. At 226880 bits these are 72 and 79: the small problem still pays most of the kernel-chain cost. The transform lengths are 8192 and 32768. The fused 1024-point stage launches only 16 blocks for the first case (including both prime planes), versus 64 blocks for the second; the tested GPU has 24 SMs. This is a concrete reason fixed scheduling and limited parallel work dominate smaller inputs.

Below NTT length 1024 the baseline launches every NTT stage separately. For the 3914-bit fixture, NTT length is 512, so it uses nine launches per transform rather than one fused block. This has now been fixed by fusing the entire small transform in shared memory. At n=512 the square graph drops from 90 to 42 kernel nodes and multiply from 100 to 44; n>=1024 is unchanged.

Alternating baseline/fused measurements, three runs each, for `3*2^3912+1`:

| Metric | Baseline median | Fused median | Speedup |
| --- | ---: | ---: | ---: |
| Automatic Proth, complete seconds | 0.65946 | 0.50360 | 1.31× |
| Forced Pocklington, complete seconds | 0.87170 | 0.58153 | 1.50× |
| Core ms/square, 256 squares | 0.12707 | 0.08648 | 1.47× |

The exact experimental binary passed 183 self-test checks, 2417 independent Lucas U/V/Q comparisons, and the `357!/29-1 --verify` full proof (2.184 s). The fix has been integrated into the prepared source, but the earlier six-candidate table remains the unmodified baseline, not a claim of a similar speedup for the other sizes.

## What would and would not help

A sliding-window exponentiation and cached odd-power transforms can reduce non-square multiplies. For the 53538-bit dense exponent, a five-bit window changes roughly 25605 non-square multiplies to about 53538/6 plus precomputation; this is around a 20% modular-operation reduction, not tenfold.

Moving from the square-root proof bound to BLS's weaker factorization requirement does not divide the long root exponent by three: this implementation's root is `(N−1)/product(distinct q)`, and the selected q are small. The already tiny tree branches are the main portion affected by factor-subset changes.

A CPU fallback must be benchmarked with the actual intended arithmetic engine. Boost is not GMP; GMP's generic modular exponentiation is not GWNUM. In these tests the standalone GMP witness reconstruction for the 53554-bit fixture took roughly 21 s, so simply replacing CUDA with a generic GMP call is not a demonstrated solution for that size.

中文结论：这六例都能证明，差距主要在精确双模NTT/通用Montgomery后端的固定开销与小规模并行利用率，不是Pocklington树在反复跑长分支。小于1024点的NTT还存在可直接修复的逐级kernel调度问题。大整数的窗口法与缓存也有收益，但单独不足以弥补10–100倍的小候选差距。

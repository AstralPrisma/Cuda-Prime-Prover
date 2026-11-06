# Changelog

## 0.1.2 — 2026-11-07

- Resident Lucas-pair CUDA Graphs with parallel modular half/subtraction and
  an optimized path when Q^k is ±1.
- Shared distinct-factor Morrison index tree; derive the full U_(N+1) check
  from a leaf instead of scanning a second full-length exponent.
- Broader parameter search, Jacobi(Q,N) screening for q=2, and Q=-1 sequences
  for N=3 mod4; use extra factors certified within the same sequence to avoid
  unnecessary complete retries. The conservative square-root proof bound is unchanged.
- CPU U/V/Q comparison under `--verify`, independent Lucas recurrence tests,
  and GMP proof-evidence regression tests.
- Complete 357779-bit `26951!/24341-1` proof: PRIME in one parameter round,
  571.159 s on RTX 4060 Laptop. Independent PFGW N+1 proof: 493.293 s.
- Fuse all NTT stages below 1024 points; on the 3914-bit fixture, the square
  graph shrinks from 90 to 42 kernel nodes. Three-run median complete proof
  improves 1.31x (automatic Proth) and 1.50x (forced Pocklington).
- Measured small Pocklington candidates and documented the remaining arithmetic
  and scheduling limits in [docs/pocklington-small.md](docs/pocklington-small.md).

## 0.1.1 — first public release

- General integer-expression input, CUDA exact NTT/CRT Montgomery arithmetic,
  PRP tests, and supported N−1/N+1 primality proofs.
- Structural factor propagation for powers, products, exact division, factorials
  and primorials; signed, expression-valued prime-factor helpers.
- Shared Pocklington exponent trees, retained certified factors, and broader
  witness search for factorial candidates.
- Fused initial NTT stages, compact terminal summaries, complete JSON logs,
  `--output-cert`, and cumulative elapsed-time display.
- Windows/Linux release builds for sm_86, sm_89, sm_100 and sm_120.
- MIT license for project-authored code, with separate dependency notices.

Performance measurements and their estimate/runtime-validation limits are in
[docs/performance.md](docs/performance.md) and [docs/validation.md](docs/validation.md).

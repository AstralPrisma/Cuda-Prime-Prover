# Changelog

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

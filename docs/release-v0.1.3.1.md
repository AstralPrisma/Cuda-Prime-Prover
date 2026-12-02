# v0.1.3.1 — Ubuntu 22.04 / CUDA 12.8 Linux rebuild

This release rebuilds the Linux executables on Ubuntu 22.04.5 with CUDA 12.8.93
so they run on the 22.04 fleet without a CUDA Toolkit.  The component version
stays **0.1.3**; there is no arithmetic or option change.

## Build and ABI

- Linux: `CudaPrimeProver_sm_86`, `sm_89`, `sm_100`, `sm_120`, built with
  `-cudart=static -static-libstdc++ -static-libgcc`.
- Maximum GLIBC symbol: **2.34**; dynamic `NEEDED` entries are only
  `libm.so.6` and `libc.so.6` (plus the loader).  No CUDA Toolkit, libstdc++ or
  libgcc is needed on the target.
- Windows: the four `sm_XX` executables rebuilt with MSVC 14.51 / CUDA 13.3.
- `sm_86`/`sm_89` require NVIDIA driver R525 or newer; `sm_100`/`sm_120`
  require R570 or newer.

## Validation

- Windows and Linux `--self-test`: 183/183 PASS; both report
  `CudaPrimeProver 0.1.3`.
- Linux `sm_86`: 29/29 checks on the RTX 3090 validation host, including the
  complete `8670^8671*8671^8672+1` Pocklington proof and the
  `2393*2^100000-1` Fermat residue.
- The 226,880-bit complete proof completed in 11.14 s on the RTX 3090
  (`sm_86`), and the 100,012-bit Fermat check returned COMPOSITE with
  `residue_low64=0x63ed21e4b92a6c59` as expected.

## Downloads

Windows x64 and Ubuntu 22.04-compatible Linux x86-64 packages contain the four
native executables, the matching source tree, `BINARY_SHA256SUMS`,
`BUILD-INFO.json` and `SOURCE_COMMIT`.

# Changelog

## 0.1.0 — 2026-12-30

Initial release: the crate form of the fleet's exact-recomputation witness.

- `Dyadic` exact type (`i128` mantissa × `i32` power-of-two exponent):
  checked +, -, ×, power-of-two division, normalization, total order,
  canonical 20-byte form. Loud overflow, no floats in the arithmetic path.
- Exact decoders: f16, bf16, f32, f64, FP8-e4m3, FP8-e5m2, NVFP4-e2m1,
  FP6-e2m3/e3m2 (fleet-proven §10 FP6→E4M3 exact embedding re-proved in
  pure integer form).
- Correctly-rounded (RNE) downcasts to f64/f32/f16/bf16 with `inexact` +
  `overflow` flags; grid-refusal exact-only E4M3/E5M2 encoders.
- `gemm::exact_dot`, `gemm::Nvfp4Gemm::recompute_f16` for the xhw dump
  layout (with the documented B_scale 4080-byte tail contract), sha256 digest
  helper, FP16 ULP distance.
- Exhaustive test suite: 65536 f16 + 65536 bf16 + 256+256 FP8 + 16 E2M1 +
  64+64 FP6 + 16×254 E2M1×E4M3 cross-product; 3036 Python `struct '<e'`
  rounding-oracle vectors; 200k Rust-native `as f32` comparisons.
- Real-data KAT: reproduces the cross-device NVFP4 GEMM digest
  `296de0d00a2a55dc05d673c07d312da007ce1756a2b716ff556dfd35dff222a7` from the
  xhw dory2 dump (skips when the dump is absent).
- CLI: `convert`, `dot` (dyadic-exact/v1 JSON), `recompute`, `law`
  (identity-death k*); exit codes 0/1/2.
- `no_std` core verified on `thumbv7em-none-eabihf`; zero dependencies;
  `#![forbid(unsafe_code)]`.

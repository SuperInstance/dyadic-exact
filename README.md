# dyadic-exact

Exact dyadic-rational arithmetic in Rust — integer fixed-point over powers of
two — for **bit-exact recomputation of low-precision neural-net math**.

Every finite value of FP16, BF16, FP32, FP64, FP8-E4M3, FP8-E5M2, NVFP4-E2M1,
and FP6-E2M3/E3M2 is a dyadic rational `m · 2^e`. `dyadic-exact` carries those
values as exact `i128`/`i32` pairs from bit decomposition to final
correctly-rounded downcast. There is **no floating-point rounding anywhere in
the arithmetic path** — so an FP16/BF16/FP8/NVFP4 GEMM dot can be recomputed
identically on any machine, and its digest used to *certify* what a device
actually produced.

## Why

This is how the fleet certifies cross-device determinism. A real NVFP4 GEMM
(Dory2-4B, M=8, N=512, K=3072) recomputed with this method produced the same
digest `296de0d00a2a55dc...` on a Jetson AGX Thor CPU and on an unrelated UNO Q
board; the GPU's own FP16 output was within 1 ULP of exact on 4095/4096
outputs (PROVENANCE.md). A `determinism-cert` consumes digests like these: if
your kernel matches the exact reference here, it is not "probably right on
average" — it is bit-decidable. The `law` CLI exposes the companion science
(report §6): with P significand bits, decimal strings stop being exact past
`k* ≈ (P − b)/log₂5` digits — which is *why* float text cannot certify
anything and exact integer representations can.

## Library

```rust
use dyadic_exact::{Dyadic, format, downcast, gemm};

// FP16 1.0 and E4M3 1.0 enter as bits — exact immediately
let a = format::from_f16(0x3C00).unwrap();
let b = format::from_e4m3(0x38).unwrap();
assert_eq!(a.mul(&b).unwrap(), Dyadic::ONE);

// A dot product that cannot drift, in any summation order
let v = vec![Dyadic::new(1, -1).unwrap(); 64];
assert_eq!(gemm::exact_dot(&v, &v).unwrap(), Dyadic::new(1, 4).unwrap()); // 16

// Correct rounding out, always with the truth flag
let r = downcast::to_f16(&Dyadic::new(2560, -11).unwrap()); // 1.25
assert_eq!((r.value, r.inexact), (0x3D00, false));
```

### Full NVFP4 GEMM recompute (xhw dump layout)

```rust
use dyadic_exact::{gemm::Nvfp4Gemm, Dyadic};
let g = Nvfp4Gemm { a_packed, a_scale, b_packed, b_scale, alpha_bits, m, n, k };
let mut a_dec = vec![Dyadic::ZERO; m * k];
let mut scratch = vec![Dyadic::ZERO; k];
let mut out = vec![0u16; m * n];
g.recompute_f16(&mut a_dec, &mut scratch, &mut out)?;
let digest = gemm::digest_f16(&out); // sha256 over LE u16 stream
```

The xhw `B_scale.f32` dump carries a documented 4080-byte tail bug —
`scales_from_le_bytes` asserts exact sizes and refuses anything but
`count*4` or `count*4 + 4080`, never interpreting the tail.

## CLI

```
dyadic-exact convert  --from f16 --hex 3C00            # exactness oracle
dyadic-exact dot      --from f16 --a 3C00,3800 --b 3C00,3800 --json
dyadic-exact recompute --weights DIR --expect 296de0d0...   # real-data KAT
dyadic-exact law      --significand 24 --b 16          # identity-death k*
```

`recompute` on the fleet dump prints (exit 0 on digest match):

```
{"schema":"dyadic-exact/v1","op":"recompute",...,"sha256_D_exact":"296de0d0...f222a7",
 "sha256_D_gpu":"5a0fa404...","bit_mismatches":1,"max_ulp_fp16":1}
```

Exit codes: 0 success, 1 data/verification failure, 2 usage error.

## Properties

- Zero dependencies; `no_std` core (feature `std` default: JSON reports + CLI);
  clean on `thumbv7em-none-eabihf`.
- `#![forbid(unsafe_code)]`; every overflow is a loud `Error`, never a wrap
  (127-bit significand headroom over every target format).
- Exhaustive-verified: all 65536 f16 and bf16, all 256 e4m3/e5m2, all 16 e2m1,
  all 64+64 fp6 codes (incl. the §10 FP6→FP8 exact embedding re-proved in
  integer form), full e2m1×e4m3 cross-product, 3036 Python-oracle rounding
  vectors, 200k native-cast comparisons, real-device digest KAT.

## License

MIT OR Apache-2.0. See PROVENANCE.md for the witness data, sibling-crate
attributions (sha256 module, format tables), and the exact commands that
re-derived every certificate constant.

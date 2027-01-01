# PROVENANCE

Rust, written 2026-12-30 on the Jetson AGX Thor it computes on. Zero
dependencies. Two pieces are attributed *copies/adaptations* of fleet-sibling
crate code (same author/fleet); everything else is new, informed by the
sources below.

## The exactness witness this crate productizes

- `~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/exact_fp16_check.py` — pure-Python
  integer/Fraction recomputation of the dory2-4B NVFP4 GEMM (M=8, N=512,
  K=3072). Its representation choices (EA = 2x the E2M1 grid, scale x 512,
  common denominator 2^20, exact Fraction -> FP16 round-half-even) are
  generalized here into the `Dyadic` type: no fixed common denominator, no
  float ever enters the arithmetic path.
- Certified cross-device values (this crate reproduces both, `tests/kat_real.rs`):
  - `sha256_D_exact = 296de0d00a2a55dc05d673c07d312da007ce1756a2b716ff556dfd35dff222a7`
    — bit-identical when computed on Thor CPU and on the UNO Q board
    (`result_thor_cpu.json`; the fleet's device-independent exactness proof).
  - `sha256_D_gpu   = 5a0fa4040a4f96b4e2db98839f73c28f2b7cfcbc801160b5382fb4aaac0f838f`
    — the cuDNN/cuBLASLt FP16 output; the GPU lands within 1 FP16 ULP of exact
    on 4095/4096 outputs (one mismatch at m=1, n=99 — both re-verified).
  - Regenerate the reference with:
    `python3 ~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/exact_fp16_check.py thor-rerun ~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/dump /tmp/dyadic_kat_ref.json`
    (run 2026-12-30 on this box; digest matched the stored witness).
- Dump-layout facts, including the **B_scale.f32 4080-byte tail bug**: the
  library refuses sizes other than `count*4` or `count*4 + 4080` and never
  interprets the tail (`Nvfp4Gemm::scales_from_le_bytes`). The Python witness
  sidesteps it with a counted `array.fromfile`; this crate asserts it instead
  (`tests/kat_real.rs` pins `b_tail == 4080`).

## Science this crate encodes (fleet experiment report
## `~/fleet-handoff/reports/groundbreaking-experiments.md`)

- **Section 6 (identity death)**: the `law` subcommand computes
  k* ~= (P - b) / log2(5), the significand-width law governing when decimal
  strings stop being exact. For FP32 (P=24) with 16 guard digits it yields
  k* ~= 3.4 — matching the experiment's observed first flip at 10^3; FP64
  (P=53) -> first flip ~10^13-band behavior per §6. `convert`'s exact-decimal
  output exists precisely to *show* the digit explosion.
- **Section 1 (validity phase diagram)**: the `inexact` flag on every
  downcast is the c-vs-eps style honest-boundary discipline: rounding is
  never silent, and the guard-order repo (`SuperInstance/guard-order 5551319`)
  is the method ancestor.
- **Section 10 (FP6 through the back door)**: the E2M3/E3M2 -> E4M3 exact
  embedding is re-proved here in pure integer form — all 64+64 codes embed
  via grid-refusal encoders (`downcast::exact_e4m3`), against the tables in
  `src/format.rs` (mirrors of `nvfp4-codec`), 0 failures.

## Attributed code

- `src/sha256.rs` — adapted from fleet sibling `nvfp4-codec` v0.1.0
  `src/sha256.rs` (same author). Changes: `no_alloc` finalization into
  caller-provided buffers, public streaming API, kept the FIPS 180-4 K/IV
  tables and the sibling's structure; KATs identical plus the same known-answer
  set (empty, "abc", 56-byte, 1e6 'a').
- `src/format.rs` tables — self-contained mirrors of `nvfp4-codec` v0.1.0
  (`e2m1::GRID` -> `E2M1_MAG2`, `fp6::E2M3_TO_E4M3`, `fp6::E3M2_TO_E4M3`).
  Deliberately NOT a crate dependency (design choice: the certificate path
  should read as few external surfaces as possible); parity is machine-checked
  in `tests/exhaustive.rs` and unit tests, so a drifted literal cannot survive.
- CLI/RESULT-line and PROVENANCE conventions from fleet siblings `uma-guard`
  (schema-versioned JSON, real-data smoke tests) and `nvfp4-codec`
  (no-default-features => pure no_std, thumbv7em CI-style check).

## Rounding stance

Every downcast is round-to-nearest, ties-to-even — the IEEE-754 default and
the rule the xhw witness's `to_fp16_bits` implements. This is deliberately
NOT the `nvfp4-codec` encoder's MidpointUp rule: that rule is for *quantizing
into* a format; this crate's job is certifying what a device produced. Ties
are exact integer half-remainders, verified against the Python `rher` on all
4096 real GEMM outputs and 3036 offline `struct.pack('<e', ...)` vectors.

## Redistributable KAT fixture (0.2.0)

The fleet dump is not redistributed. `examples/gen_kat.rs` builds a small
NVFP4 GEMM (M=2, N=2, K=16) and a small MXFP4 GEMM (M=2, N=2, K=32) and
recomputes both with this crate's exact core. The generator printed:

- NVFP4 fixture digest `644f65fe178aed6c6f18dfb80cba0f19d149a3ead292443cf20412114d71f37c`
- MXFP4 fixture digest `5b1f9786216a63fb4939418b5e884c6a631dc9dbba113f26deaea9ffb662d8da`

`tests/kat_fixture.rs` pins those digests and always runs. The historical
fleet digest `296de0d0...` remains in `tests/kat_real.rs` and still skips
when the dump is absent.

OCP MX decode follows the Microscaling Specification Version 1.1,
document date 10/9/2026, fetched 2027-01-01. The independent oracle in
`tests/mx_oracle.rs` is built from §5.3 and §5.4.1 of that extract and
does not call this crate's decoder.

## Verification performed (2026-12-30, Jetson AGX Thor, rustc 1.100.1)

- `cargo test --release`: 24 unit + 7 exhaustive + 3 oracle + 1 real-data KAT
  + 1 doctest — all green, zero warnings.
- Exhaustive conversions: 65536 f16, 65536 bf16, 256 e4m3, 256 e5m2, 16 e2m1,
  64 e2m3, 64 e3m2, and the full 16x254 e2m1xe4m3 scale cross-product.
- Rounding oracles: 3036 Python `struct '<e'` vectors (midpoint ties,
  subnormal band, overflow, signed zero) + 200k LCG f64 samples vs Rust's own
  IEEE-correct `f64 as f32` + consecutive-f32 midpoint tie set.
- no_std: `cargo build --no-default-features` and
  `--target thumbv7em-none-eabihf --no-default-features` both clean.
- Real data: `dyadic-exact recompute --weights <xhw/dump>` reproduces
  `296de0d0...` in 0.135 s (Python witness: 1.33 s, same result), skips the
  4080-byte B_scale tail, and re-finds exactly 1 GPU bit-mismatch, max 1 ULP.

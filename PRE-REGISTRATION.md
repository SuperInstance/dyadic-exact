# PRE-REGISTRATION — dyadic-exact 0.2.0 OCP MX coverage + unconditional KAT

Frozen before the first `cargo test` of this 0.2.0 candidate, and before
RESULTS.md exists for this pass. Kill text below is not retuned after
measuring. No `target/` directory existed at freeze.

Base: published crates.io tarball `dyadic-exact` 0.1.0, sha256
`463a1fd36e99370a016b9d5feebddd6621cdd903992d62f2c1d807d6999014cc`.

Spec authority for the oracle: OCP Microscaling (MX) Specification
Version 1.1, document date 10/9/2026, fetched 2027-01-01 from
https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/
and the PDF https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf.
The oracle is built from §5.1, §5.3, and §5.4.1 of that extract. It does
not call this crate's decoder.

Scope: additive MXFP4 / MXFP8 / MXFP6 block-scale decode, MX block GEMM
recompute with sha256 digests, RNE FP8 encoders, a redistributable KAT
fixture, and a bench example. The published NVFP4 f16-out path stays.
MXINT8 is out of this pass.

Two-number law: every rate printed from this battery carries its
denominator.

## Packing named by this crate

OCP MX v1.1 does not prescribe physical layout. This crate names:

- MXFP8: 32 bytes, element `i` at byte `i`.
- MXFP4: 16 bytes, element `2i` in the low nibble, element `2i+1` in the high nibble.
- MXFP6: 24 bytes, little-endian bitstream, element `i` in bits `[6i, 6i+6)`.
- Scales stored separately, one UE8M0 byte per block of 32.

## Published suite inventory (source count, not yet run)

- library unit tests: 24 (`dyadic` 7, `format` 5, `downcast` 7, `gemm` 4, `sha256` 1)
- `tests/exhaustive.rs`: 7
- `tests/rounding_oracle.rs`: 3
- `tests/kat_real.rs`: 1 (published body skips when the fleet dump is absent)
- library doctest: 1

## Kills

A kill holds only when the observed comparison matches the expected
row. A mismatch is not repaired by relaxing semantics, changing a
golden, or dropping a case.

| ID | Procedure | Expected |
| --- | --- | --- |
| K1 | Re-run the published 0.1.0 suite. Existing test bodies stay the published assertions. | 24/24 unit, 7/7 exhaustive, 3/3 rounding_oracle. `kat_real` stays byte-identical; on this host the fleet dump is absent, so the published skip is the identical re-fire. |
| K2 | MX decode versus an independent oracle on the full code domain. Finite scale×element pairs are exhaustive. NaN scale `0xFF` refuses. Non-finite FP8 elements with a finite scale refuse. | MXFP4 `4080/4080`; MXFP8-E4M3 `64770/64770`; MXFP8-E5M2 `63240/63240`; MXFP6-E2M3 `16320/16320`; MXFP6-E3M2 `16320/16320`. Print each as `matched/total`. |
| K3 | Planted wrong scale: seeded MX GEMMs, one scale byte flipped, sha256 of the f16 output must change. | Every planted flip changes the digest. Print `wrong-scale digest changed: N/N`. |

ANY failure of K1, K2, or K3 stops the release.

K2 denominators, derived from the spec before the run:

- UE8M0 finite codes: `0x00..=0xFE` = 255. NaN = `0xFF`.
- E2M1 finite codes: 16. `255*16 = 4080`.
- E4M3 finite codes: 254. `255*254 = 64770`.
- E5M2 finite codes: 248. `255*248 = 63240`.
- E2M3 and E3M2 finite codes: 64 each. `255*64 = 16320`.

Companion checks, not substitutes for the kills: RNE FP8 round-trip on
every finite code; redistributable KAT digest match; bench prints counts
with denominators.

## Seed

Wrong-scale sweep seed `0xD1AD1C0E2A020003`, generator xorshift64.
64 planted GEMMs. Each GEMM is MXFP4, M=1, N=1, K=32. One scale byte
is flipped to a different finite UE8M0 code.

## MSRV lock procedure

The crate declares rust-version 1.74. The published lockfile is version 3.
There is no parent workspace lock. If `cargo +1.74.0 test --locked`
cannot read the lockfile, move `Cargo.lock` aside, run the MSRV tests,
then restore the lockfile byte-identical and record both sha256 values.
The lockfile is not edited to make the MSRV leg pass. Because MSRV is
below 1.78, the lockfile stays version 3.

## Non-claims

MXINT8 decode stays out of this pass. GPU MX kernels stay `[design]`.
The fleet dump digest `296de0d0...` stays the historical witness and is
not re-derived here unless the dump is present. Values whose magnitude
exceeds binary32 are returned as exact dyadics; OCP MX v1.1 §5.1 leaves
that case implementation-defined. This lane does not publish 0.2.0.

Kills registered: 3.

//! # dyadic-exact
//!
//! Exact dyadic-rational arithmetic — integer fixed-point over powers of two —
//! for bit-exact recomputation of low-precision neural-net math.
//!
//! Every finite value of FP16, BF16, FP32, FP64, FP8-E4M3, FP8-E5M2, NVFP4
//! E2M1, and FP6 E2M3/E3M2 is a **dyadic rational** `m · 2^e`. This crate
//! carries those values as exact `i128`/`i32` pairs from the first bit
//! decomposition to the final correctly-rounded downcast, so a dot product or
//! an entire NVFP4 GEMM can be recomputed with *zero* floating-point
//! rounding and *zero* platform dependence. That is the crate form of the
//! fleet's proven cross-device exactness witness: the same integers on Thor
//! and UNO Q produced the identical digest `296de0d0...` (PROVENANCE.md).
//!
//! - [`dyadic::Dyadic`] — the exact type: +, -, * (no division except by
//!   powers of two), total order, canonical byte form. Overflow is a loud
//!   [`dyadic::Error`], never a silent wrap.
//! - [`format`] — typed conversion boundaries INTO the exact world (f16,
//!   bf16, f32, f64, e4m3, e5m2, e2m1, e2m3, e3m2).
//! - [`downcast`] — correct rounding (RNE) OUT, always with an `inexact`
//!   flag, plus exact-only FP8 encoders that refuse to round.
//! - [`gemm`] — [`gemm::exact_dot`] and [`gemm::Nvfp4Gemm::recompute_f16`]
//!   for the xhw dump layout, [`gemm::MxGemm::recompute_f16`] for OCP MX
//!   v1.1 blocks, sha256 digest helper, FP16 ULP distance.
//! - [`mx`] — OCP MX v1.1 UE8M0 block-scale decode for MXFP4, MXFP6, and
//!   MXFP8. Packing is named in that module; the spec does not prescribe it.
//! - [`sha256`] — allocation-free FIPS 180-4 hasher (adapted from the fleet
//!   sibling `nvfp4-codec`, attribution in-module).
//! - `json` (feature `std`) — `dyadic-exact/v1` report writer.
//!
//! No floats appear anywhere in the arithmetic path. The `std` feature
//! (default) adds JSON reports and the CLI; `--no-default-features` is a pure
//! `no_std` core (CI-checked against `thumbv7em-none-eabihf`).
//!
//! ## Quick tour
//!
//! ```
//! use dyadic_exact::{Dyadic, format, downcast, gemm};
//!
//! // FP16 1.0 enters as bits -> exact Dyadic (1 * 2^0)
//! let a = format::from_f16(0x3C00).unwrap();
//! let b = format::from_e4m3(0x38).unwrap(); // 1.0 on the e4m3 grid
//! assert_eq!(a.mul(&b).unwrap(), Dyadic::ONE);
//!
//! // 0.5 + 0.25 + ... 64 terms never drift (order-free, exact)
//! let v = core::iter::repeat(Dyadic::new(1, -1).unwrap()).take(64).collect::<Vec<_>>();
//! assert_eq!(gemm::exact_dot(&v, &v).unwrap(), Dyadic::new(1, 4).unwrap());
//!
//! // every downcast carries the truth flag
//! let r = downcast::to_f16(&Dyadic::new(2048 + 512, -11).unwrap()); // 1.25 exactly
//! assert_eq!((r.value, r.inexact), (0x3D00, false));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod downcast;
pub mod dyadic;
pub mod format;
pub mod gemm;
pub mod mx;
pub mod sha256;

#[cfg(feature = "std")]
pub mod json;

pub use downcast::{to_bf16, to_f16, to_f32, to_f32_bits, to_f64, to_f64_bits};
pub use dyadic::{Dyadic, Error, Rounded};
pub use format::{
    from_bf16, from_e2m1, from_e2m3, from_e3m2, from_e4m3, from_e5m2, from_f16, from_f32, from_f64,
};
pub use gemm::exact_dot;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
#[allow(missing_docs)]
struct ReadmeDoctests;

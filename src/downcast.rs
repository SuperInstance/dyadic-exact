//! Correctly-rounded downcasts `Dyadic -> target format`, always with an
//! explicit `inexact` flag, plus exact-only encoders that *refuse* to round.
//!
//! Rounding is round-to-nearest, ties-to-even (RNE) computed on exact
//! integers — never a host float cast. Oracle tests (`tests/rounding_oracle.rs`,
//! `tests/exhaustive.rs`) check the paths against (a) Rust's own IEEE-correct
//! `f64 as f32`, (b) Python `struct.pack('<e', ...)` vectors generated offline,
//! (c) exhaustive bit round-trips, (d) hand-written tie/subnormal/overflow KATs.

use crate::dyadic::{Dyadic, Rounded};

/// The `rher` of exact_fp16_check.py:19 generalized: round `m / 2^s`
/// half-to-even (s > 0), exact left shift (s <= 0). Returns (q, inexact).
fn rne_shift(m: u128, s: i32) -> (u128, bool) {
    if s <= 0 {
        // exact left shift; every call site proves the result fits u128
        let q = m.checked_shl((-s) as u32).expect("dyadic-exact: shift fit");
        return (q, false);
    }
    if s >= 128 {
        // m < 2^127 < half: rounds down, inexact iff nonzero
        return (0, m != 0);
    }
    let q = m >> s;
    let half = 1u128 << (s - 1);
    let rem = m & ((half << 1) - 1);
    let inexact = rem != 0;
    if rem > half || (rem == half && (q & 1) == 1) {
        (q + 1, inexact)
    } else {
        (q, inexact)
    }
}

/// Generic IEEE-754 interchange-format downcast core. Inputs: *positive*
/// normalized odd mantissa, exponent, significand width, bias. Output:
/// pattern WITHOUT the sign bit, plus (inexact, overflow-to-inf).
fn downcast_pattern(m: u128, exp: i32, mant_bits: u32, bias: i32) -> (u64, bool, bool) {
    debug_assert!(m != 0 && m & 1 == 1);
    let bl = 128 - m.leading_zeros();
    let ebits = (bias + 1).ilog2() + 1; // bias = 2^(ebits-1) - 1
    let e = bl as i64 - 1 + exp as i64; // value in [2^e, 2^(e+1))
    let emin = 1 - bias as i64; // min normal exponent
    let emax = bias as i64; // finite values have e <= emax
    let hidden = 1u128 << mant_bits;
    let inf_pat = ((1u64 << ebits) - 1) << mant_bits;
    if e >= emin {
        let s = bl as i32 - (mant_bits as i32 + 1);
        let (q, inexact) = rne_shift(m, s);
        if q == hidden << 1 {
            // mantissa rounds up one full binade: exponent +1, mantissa field zero
            if e + 1 > emax {
                return (inf_pat, true, true);
            }
            return (((e + 1 + bias as i64) as u64) << mant_bits, inexact, false);
        }
        if e > emax {
            // finite source overflowing to infinity is ALWAYS inexact (IEEE)
            return (inf_pat, true, true);
        }
        (
            ((e + bias as i64) as u64) << mant_bits | (q - hidden) as u64,
            inexact,
            false,
        )
    } else {
        // subnormal band: q = round(value * 2^(mant_bits - emin)); grid 2^-G
        // with G = mant_bits + bias - 1 (f16: 2^-24, cf. exact_fp16_check.py:30
        // `rher(f * (1 << 24))`).
        let s = emin - mant_bits as i64 - exp as i64;
        let (q, inexact) = rne_shift(m, s as i32);
        if q == 0 {
            (0, true, false) // underflow to signed zero (Python keeps the sign)
        } else if q >= hidden {
            // rounded up into the min-normal binade (bits: exp field 1, mant 0)
            (1u64 << mant_bits, inexact, false)
        } else {
            (q as u64, inexact, false)
        }
    }
}

fn split(d: &Dyadic) -> Option<(bool, u128, i32)> {
    if d.is_zero() {
        return None;
    }
    let (m, e) = d.raw();
    Some((m < 0, m.unsigned_abs(), e))
}

/// To FP16 bit pattern (`u16`), RNE, with inexact flag. Semantics match
/// `to_fp16_bits` of the xhw witness (exact_fp16_check.py:27) — overflow to
/// `0x7C00`, underflow to signed zero, round-half-even — and `tests/kat_real.rs`
/// certifies bit-exact agreement with the Python on all 4096 real outputs.
pub fn to_f16(d: &Dyadic) -> Rounded<u16> {
    let (neg, m, e) = match split(d) {
        Some(x) => x,
        None => {
            return Rounded {
                value: 0,
                inexact: false,
                overflow: false,
            }
        }
    };
    let (pat, inexact, overflow) = downcast_pattern(m, e, 10, 15);
    Rounded {
        value: if neg { pat as u16 | 0x8000 } else { pat as u16 },
        inexact,
        overflow,
    }
}

/// To BFLOAT16 bit pattern, RNE.
pub fn to_bf16(d: &Dyadic) -> Rounded<u16> {
    let (neg, m, e) = match split(d) {
        Some(x) => x,
        None => {
            return Rounded {
                value: 0,
                inexact: false,
                overflow: false,
            }
        }
    };
    let (pat, inexact, overflow) = downcast_pattern(m, e, 7, 127);
    Rounded {
        value: if neg { pat as u16 | 0x8000 } else { pat as u16 },
        inexact,
        overflow,
    }
}

/// To IEEE binary32 raw bits, RNE.
pub fn to_f32_bits(d: &Dyadic) -> Rounded<u32> {
    let (neg, m, e) = match split(d) {
        Some(x) => x,
        None => {
            return Rounded {
                value: 0,
                inexact: false,
                overflow: false,
            }
        }
    };
    let (pat, inexact, overflow) = downcast_pattern(m, e, 23, 127);
    Rounded {
        value: if neg {
            pat as u32 | 0x8000_0000
        } else {
            pat as u32
        },
        inexact,
        overflow,
    }
}

/// To f32 value (float appears only at this typed output boundary).
pub fn to_f32(d: &Dyadic) -> Rounded<f32> {
    let r = to_f32_bits(d);
    Rounded {
        value: f32::from_bits(r.value),
        inexact: r.inexact,
        overflow: r.overflow,
    }
}

/// To IEEE binary64 raw bits, RNE.
pub fn to_f64_bits(d: &Dyadic) -> Rounded<u64> {
    let (neg, m, e) = match split(d) {
        Some(x) => x,
        None => {
            return Rounded {
                value: 0,
                inexact: false,
                overflow: false,
            }
        }
    };
    let (pat, inexact, overflow) = downcast_pattern(m, e, 52, 1023);
    Rounded {
        value: if neg { pat | (1u64 << 63) } else { pat },
        inexact,
        overflow,
    }
}

/// To f64 value (typed output boundary only).
pub fn to_f64(d: &Dyadic) -> Rounded<f64> {
    let r = to_f64_bits(d);
    Rounded {
        value: f64::from_bits(r.value),
        inexact: r.inexact,
        overflow: r.overflow,
    }
}

/// Exact-only FP8 E4M3 encoder: `Some(byte)` iff the value sits *on* the e4m3
/// grid — it refuses to round. This refusal is what §10 of
/// groundbreaking-experiments.md proved for FP6 (64/64 embed exactly) and what
/// `tests/exhaustive.rs` re-proves here in pure integer form.
pub fn exact_e4m3(d: &Dyadic) -> Option<u8> {
    let (neg, m, e) = match split(d) {
        Some(x) => x,
        None => return Some(0x00), // canonical zero -> +0 byte (-0 folds)
    };
    let bl = 128 - m.leading_zeros();
    let ev = bl as i64 - 1 + e as i64;
    let code: u8 = if bl <= 4 && (-6i64..=8).contains(&ev) {
        let t = (m << (4 - bl)) as u8; // significand 8+M in [8, 15]
        (((ev as i32 + 7) as u8) << 3) | (t - 8)
    } else if (-9i64..=-7).contains(&ev) {
        let s = (e + 9) as u32; // ev >= -9 forces e >= -9 (bl >= 1)
        let mshift = m << s; // denorm M * 2^-9, M in 1..=7
        if mshift < 8 {
            mshift as u8
        } else {
            return None;
        }
    } else {
        return None;
    };
    Some(if neg { code | 0x80 } else { code })
}

/// Exact-only FP8 E5M2 encoder (grid refusal; normal `(4+m)*2^(E-17)`,
/// denorm `M*2^-16`, max finite 57344 = 0x7B).
pub fn exact_e5m2(d: &Dyadic) -> Option<u8> {
    let (neg, m, e) = match split(d) {
        Some(x) => x,
        None => return Some(0x00),
    };
    let bl = 128 - m.leading_zeros();
    let ev = bl as i64 - 1 + e as i64;
    let code: u8 = if bl <= 3 && (-14i64..=15).contains(&ev) {
        let t = (m << (3 - bl)) as u8; // 4..7
        (((ev as i32 + 15) as u8) << 2) | (t - 4)
    } else if (-16i64..=-15).contains(&ev) {
        let s = (e + 16) as u32; // ev >= -16 forces e >= -16 (bl >= 1)
        let mshift = m << s; // denorm M * 2^-16, M in 1..=3
        if mshift < 4 {
            mshift as u8
        } else {
            return None;
        }
    } else {
        return None;
    };
    Some(if neg { code | 0x80 } else { code })
}

/// RNE encode to OCP FP8 E4M3. Complements [`exact_e4m3`], which refuses
/// to round. Overflow uses the SAT rule from OCP MX v1.1 Table 3: the
/// result clamps to ±448 (`0x7E` / `0xFE`) and `overflow` is set. Finite
/// inputs never produce the NaN slots `0x7F` / `0xFF`.
pub fn to_e4m3(d: &Dyadic) -> Rounded<u8> {
    rne_fp8(
        d,
        Fp8Enc {
            mant_bits: 3,
            bias: 7,
            emin: -6,
            emax: 8,
            max_mant_at_emax: 6,
            sat_code: 0x7e,
            inf_code: None,
        },
    )
}

/// RNE encode to OCP FP8 E5M2. Complements [`exact_e5m2`]. Overflow uses
/// the NONSAT rule from OCP MX v1.1 Table 3: the result is ±Inf
/// (`0x7C` / `0xFC`) and `overflow` is set.
pub fn to_e5m2(d: &Dyadic) -> Rounded<u8> {
    rne_fp8(
        d,
        Fp8Enc {
            mant_bits: 2,
            bias: 15,
            emin: -14,
            emax: 15,
            max_mant_at_emax: 3,
            sat_code: 0x7b,
            inf_code: Some(0x7c),
        },
    )
}

/// Encoding parameters for one FP8 format.
struct Fp8Enc {
    mant_bits: u32,
    bias: i32,
    emin: i64,
    emax: i64,
    max_mant_at_emax: u64,
    sat_code: u8,
    inf_code: Option<u8>,
}

/// Round `d` to a minifloat. `emax` is the largest finite unbiased exponent.
/// `max_mant_at_emax` is the largest finite mantissa field at that exponent.
/// `sat_code` is the positive SAT overflow code. `inf_code`, when present, is
/// the positive Inf code used instead of SAT.
fn rne_fp8(d: &Dyadic, spec: Fp8Enc) -> Rounded<u8> {
    let mant_bits = spec.mant_bits;
    let bias = spec.bias;
    let emin = spec.emin;
    let emax = spec.emax;
    let max_mant_at_emax = spec.max_mant_at_emax;
    let sat_code = spec.sat_code;
    let inf_code = spec.inf_code;
    let (neg, m, exp) = match split(d) {
        Some(x) => x,
        None => {
            return Rounded {
                value: 0,
                inexact: false,
                overflow: false,
            }
        }
    };
    let sign = if neg { 0x80 } else { 0 };
    let overflow_code = inf_code.unwrap_or(sat_code);
    let bl = 128 - m.leading_zeros();
    let e = bl as i64 - 1 + exp as i64;
    let hidden = 1u128 << mant_bits;
    if e >= emin {
        let s = bl as i32 - (mant_bits as i32 + 1);
        let (mut q, inexact) = rne_shift(m, s);
        let mut ee = e;
        if q == hidden << 1 {
            ee += 1;
            q = hidden;
        }
        let mant_field = (q - hidden) as u64;
        if ee > emax || (ee == emax && mant_field > max_mant_at_emax) {
            return Rounded {
                value: overflow_code | sign,
                inexact: true,
                overflow: true,
            };
        }
        let code = (((ee as i32 + bias) as u8) << mant_bits) | (mant_field as u8);
        Rounded {
            value: code | sign,
            inexact,
            overflow: false,
        }
    } else {
        // subnormal quantum is 2^(emin - mant_bits)
        let quantum_exp = emin - mant_bits as i64;
        let s = quantum_exp - exp as i64;
        let (q, inexact) = rne_shift(m, s as i32);
        if q == 0 {
            Rounded {
                value: sign,
                inexact: true,
                overflow: false,
            }
        } else if q >= hidden {
            // rounded up into the min-normal binade
            Rounded {
                value: (1u8 << mant_bits) | sign,
                inexact,
                overflow: false,
            }
        } else {
            Rounded {
                value: (q as u8) | sign,
                inexact,
                overflow: false,
            }
        }
    }
}

/// True iff `d` is exactly representable as a finite FP16 value.
pub fn is_exact_f16(d: &Dyadic) -> bool {
    if d.is_zero() {
        return true;
    }
    let (_, m, e) = split(d).unwrap();
    let bl = 128 - m.leading_zeros();
    let ev = bl as i64 - 1 + e as i64;
    (bl <= 11 && (-14i64..=15).contains(&ev))
        || (ev < -14 && e >= -24 && bl + (e + 24) as u32 <= 11)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format;

    #[test]
    fn rne_ties_f16() {
        // 1025.5 * 2^-10: tie between 1025 and 1026 -> even -> 1026? q=m>>1=512...
        // construct directly: value = (1 + k/1024) + half-ulp ties
        let d = Dyadic::new(2051, -11).unwrap(); // 1025.5 * 2^-10
        assert_eq!(to_f16(&d).value, 0x3C00 | 2); // 1026 (even) mantissa
        let d = Dyadic::new(2049, -11).unwrap(); // 1024.5 -> tie -> 1024 (even)
        assert_eq!(to_f16(&d).value, 0x3C00);
        let d = Dyadic::new(2053, -11).unwrap(); // 1026.5 -> 1026 (even)
        assert_eq!(to_f16(&d).value, 0x3C00 | 2);
        let d = Dyadic::new(2055, -11).unwrap(); // 1027.5 -> 1028
        assert_eq!(to_f16(&d).value, 0x3C00 | 4);
    }

    #[test]
    fn overflow_and_underflow_f16() {
        let big = Dyadic::new(2049, 5).unwrap(); // 65568 > 65504
        let r = to_f16(&big);
        assert_eq!(r.value, 0x7C00);
        assert!(r.overflow && r.inexact);
        assert_eq!(to_f16(&big.neg()).value, 0xFC00);
        let tiny = Dyadic::new(1, -25).unwrap(); // below half of min denorm
        let r = to_f16(&tiny);
        assert_eq!(r.value, 0x0000);
        assert!(r.inexact);
        assert_eq!(to_f16(&tiny.neg()).value, 0x8000); // signed zero, Python parity
        let half = Dyadic::new(1, -26).unwrap(); // exactly half min denorm -> tie -> even -> 0
        assert_eq!(to_f16(&half).value, 0x0000);
    }

    #[test]
    fn roundtrip_exhaustive_f16() {
        for bits in 0u32..0x10000 {
            let b = bits as u16;
            if b & 0x7c00 == 0x7c00 {
                assert!(format::from_f16(b).is_err(), "{:04X} should reject", b);
                continue;
            }
            let d = format::from_f16(b).unwrap();
            let r = to_f16(&d);
            assert!(!r.inexact, "inexact for {:04X}", b);
            let back = r.value;
            let ok = back == b || (b == 0x8000 && back == 0); // -0 folds to +0
            assert!(ok, "roundtrip {:04X} -> {:04X}", b, back);
            assert!(is_exact_f16(&d));
        }
    }

    #[test]
    fn roundtrip_exhaustive_bf16() {
        for bits in 0u32..0x10000 {
            let b = bits as u16;
            if b & 0x7f80 == 0x7f80 {
                assert!(format::from_bf16(b).is_err());
                continue;
            }
            let d = format::from_bf16(b).unwrap();
            let r = to_bf16(&d);
            assert!(!r.inexact);
            let ok = r.value == b || (b == 0x8000 && r.value == 0);
            assert!(ok, "bf16 {:04X} -> {:04X}", b, r.value);
        }
    }

    #[test]
    fn exact_e4m3_matches_embed_tables() {
        for c in 0u8..64 {
            let d = format::from_e2m3(c);
            let code = exact_e4m3(&d).expect("e2m3 must embed exactly");
            // sign of zero folds in Dyadic (documented); the fleet table keeps 0x80
            let ok = code == format::E2M3_TO_E4M3[c as usize]
                || (d.is_zero() && format::E2M3_TO_E4M3[c as usize] == 0x80);
            assert!(ok, "e2m3 {:02X}", c);
            let d = format::from_e3m2(c);
            let code = exact_e4m3(&d).expect("e3m2 must embed exactly");
            let ok = code == format::E3M2_TO_E4M3[c as usize]
                || (d.is_zero() && format::E3M2_TO_E4M3[c as usize] == 0x80);
            assert!(ok, "e3m2 {:02X}", c);
        }
    }

    #[test]
    fn e4m3_e5m2_exhaustive_exactness() {
        for b in 0u32..256 {
            let byte = b as u8;
            match format::from_e4m3(byte) {
                Ok(d) => {
                    let enc = exact_e4m3(&d).expect("e4m3 decode is on grid");
                    let ok = enc == byte || (byte == 0x80 && enc == 0x00);
                    assert!(ok, "e4m3 {:02X} -> {:02X}", byte, enc);
                }
                Err(e) => {
                    assert_eq!(e, crate::dyadic::Error::NonFinite);
                    assert_eq!(byte & 0x7f, 0x7f);
                }
            }
            match format::from_e5m2(byte) {
                Ok(d) => {
                    let enc = exact_e5m2(&d).expect("e5m2 decode is on grid");
                    let ok = enc == byte || (byte == 0x80 && enc == 0x00);
                    assert!(ok, "e5m2 {:02X} -> {:02X}", byte, enc);
                }
                Err(e) => {
                    assert_eq!(e, crate::dyadic::Error::NonFinite);
                    assert!(byte & 0x7f >= 0x7c);
                }
            }
        }
    }

    #[test]
    fn f32_f64_band_roundtrips() {
        // every f16 is exact in f32/f64/bf16
        for bits in 0u32..0x10000 {
            let b = bits as u16;
            if b & 0x7c00 == 0x7c00 {
                continue;
            }
            let d = format::from_f16(b).unwrap();
            let f32r = to_f32_bits(&d);
            assert!(!f32r.inexact);
            let f64r = to_f64_bits(&d);
            assert!(!f64r.inexact);
            // f32 -> f64 exact and consistent with Rust's own widening cast
            let r32 = f32::from_bits(f32r.value);
            assert_eq!(f64r.value, (r32 as f64).to_bits());
        }
        // all f32 subnormals of a sign + a sweep of exponents round-trip exact
        for m in 0u32..0x1000 {
            let d = format::from_f32_bits(m).unwrap(); // tiny subnormals
            let r = to_f32_bits(&d);
            assert_eq!((r.value, r.inexact), (m, false));
            let d = format::from_f32_bits(0x7f00_0000 | m).unwrap(); // top exponent
            let r = to_f32_bits(&d);
            assert_eq!((r.value, r.inexact), (0x7f00_0000 | m, false));
        }
    }
}

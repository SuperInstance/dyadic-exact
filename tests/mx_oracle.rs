//! Independent MX decode oracle.
//!
//! The oracle below is built from OCP MX v1.1 §5.3 and §5.4.1. It does
//! not call `dyadic_exact::mx` or `dyadic_exact::format`. Finite
//! scale×element pairs are exhaustive. Every printed rate carries its
//! denominator.

use dyadic_exact::mx::{decode_scaled, MxFormat};
use dyadic_exact::Dyadic;

fn dyad(mant: i128, exp: i32) -> Dyadic {
    Dyadic::new(mant, exp).expect("oracle dyadic")
}

/// §5.4.1: finite UE8M0 code `c` is `2^(c-127)`. `0xFF` is NaN.
fn oracle_ue8m0(code: u8) -> Option<Dyadic> {
    if code == 0xff {
        None
    } else {
        Some(dyad(1, code as i32 - 127))
    }
}

/// §5.3: normal `(-1)^S * 2^(E-bias) * (1 + 2^-m * M)`;
/// subnormal `(-1)^S * 2^(1-bias) * (2^-m * M)`.
fn oracle_fp(sign: u8, exp: u8, mant: u8, bias: i32, mant_bits: u32) -> Dyadic {
    let mag = if exp == 0 {
        // M * 2^(1 - bias - mant_bits)
        dyad(mant as i128, 1 - bias - mant_bits as i32)
    } else {
        let hidden = 1i128 << mant_bits;
        dyad(hidden | mant as i128, exp as i32 - bias - mant_bits as i32)
    };
    if sign != 0 {
        mag.neg()
    } else {
        mag
    }
}

fn oracle_e2m1(code: u8) -> Dyadic {
    let c = code & 0x0f;
    oracle_fp(c >> 3, (c >> 1) & 0x3, c & 1, 1, 1)
}

fn oracle_e2m3(code: u8) -> Dyadic {
    let c = code & 0x3f;
    oracle_fp(c >> 5, (c >> 3) & 0x3, c & 7, 1, 3)
}

fn oracle_e3m2(code: u8) -> Dyadic {
    let c = code & 0x3f;
    oracle_fp(c >> 5, (c >> 2) & 0x7, c & 3, 3, 2)
}

fn oracle_e4m3(code: u8) -> Option<Dyadic> {
    if code & 0x7f == 0x7f {
        None
    } else {
        Some(oracle_fp(code >> 7, (code >> 3) & 0x0f, code & 7, 7, 3))
    }
}

fn oracle_e5m2(code: u8) -> Option<Dyadic> {
    if code & 0x7f >= 0x7c {
        None
    } else {
        Some(oracle_fp(code >> 7, (code >> 2) & 0x1f, code & 3, 15, 2))
    }
}

fn oracle_elem(fmt: MxFormat, code: u8) -> Option<Dyadic> {
    match fmt {
        MxFormat::Fp4 => Some(oracle_e2m1(code)),
        MxFormat::Fp6E2m3 => Some(oracle_e2m3(code)),
        MxFormat::Fp6E3m2 => Some(oracle_e3m2(code)),
        MxFormat::Fp8E4m3 => oracle_e4m3(code),
        MxFormat::Fp8E5m2 => oracle_e5m2(code),
    }
}

fn oracle_scaled(fmt: MxFormat, elem: u8, scale: u8) -> Option<Dyadic> {
    let x = oracle_ue8m0(scale)?;
    let p = oracle_elem(fmt, elem)?;
    Some(p.mul(&x).expect("oracle product fits"))
}

fn sweep(fmt: MxFormat, elem_codes: u16, name: &str, expect_total: usize) {
    let mut matched = 0usize;
    let mut total = 0usize;
    for scale in 0u8..=0xfe {
        for elem in 0..elem_codes {
            let want = oracle_scaled(fmt, elem as u8, scale).expect("finite oracle");
            let got = decode_scaled(fmt, elem as u8, scale).expect("finite decode");
            assert_eq!(got, want, "{name} elem {elem} scale {scale}");
            matched += 1;
            total += 1;
        }
    }
    println!("{name} matched: {matched}/{total}");
    assert_eq!(total, expect_total);
    assert_eq!(matched, expect_total);
}

#[test]
fn mxfp4_matches_independent_oracle() {
    sweep(MxFormat::Fp4, 16, "MXFP4", 4080);
}

#[test]
fn mxfp8_e4m3_matches_independent_oracle() {
    let mut matched = 0usize;
    let mut total = 0usize;
    let mut refused = 0usize;
    let mut refuse_total = 0usize;
    for scale in 0u8..=0xfe {
        for elem in 0u16..256 {
            match oracle_e4m3(elem as u8) {
                Some(p) => {
                    let x = oracle_ue8m0(scale).unwrap();
                    let want = p.mul(&x).unwrap();
                    let got = decode_scaled(MxFormat::Fp8E4m3, elem as u8, scale).unwrap();
                    assert_eq!(got, want, "E4M3 elem {elem} scale {scale}");
                    matched += 1;
                    total += 1;
                }
                None => {
                    assert!(decode_scaled(MxFormat::Fp8E4m3, elem as u8, scale).is_err());
                    refused += 1;
                    refuse_total += 1;
                }
            }
        }
    }
    println!("MXFP8-E4M3 matched: {matched}/{total}");
    println!("MXFP8-E4M3 nonfinite refused: {refused}/{refuse_total}");
    assert_eq!((matched, total), (64770, 64770));
    assert_eq!((refused, refuse_total), (510, 510));
}

#[test]
fn mxfp8_e5m2_matches_independent_oracle() {
    let mut matched = 0usize;
    let mut total = 0usize;
    let mut refused = 0usize;
    let mut refuse_total = 0usize;
    for scale in 0u8..=0xfe {
        for elem in 0u16..256 {
            match oracle_e5m2(elem as u8) {
                Some(p) => {
                    let x = oracle_ue8m0(scale).unwrap();
                    let want = p.mul(&x).unwrap();
                    let got = decode_scaled(MxFormat::Fp8E5m2, elem as u8, scale).unwrap();
                    assert_eq!(got, want, "E5M2 elem {elem} scale {scale}");
                    matched += 1;
                    total += 1;
                }
                None => {
                    assert!(decode_scaled(MxFormat::Fp8E5m2, elem as u8, scale).is_err());
                    refused += 1;
                    refuse_total += 1;
                }
            }
        }
    }
    println!("MXFP8-E5M2 matched: {matched}/{total}");
    println!("MXFP8-E5M2 nonfinite refused: {refused}/{refuse_total}");
    assert_eq!((matched, total), (63240, 63240));
    assert_eq!((refused, refuse_total), (2040, 2040));
}

#[test]
fn mxfp6_matches_independent_oracle() {
    sweep(MxFormat::Fp6E2m3, 64, "MXFP6-E2M3", 16320);
    sweep(MxFormat::Fp6E3m2, 64, "MXFP6-E3M2", 16320);
}

#[test]
fn nan_scale_refuses_every_format() {
    let formats = [
        (MxFormat::Fp4, 16u16, "MXFP4"),
        (MxFormat::Fp6E2m3, 64, "MXFP6-E2M3"),
        (MxFormat::Fp6E3m2, 64, "MXFP6-E3M2"),
        (MxFormat::Fp8E4m3, 256, "MXFP8-E4M3"),
        (MxFormat::Fp8E5m2, 256, "MXFP8-E5M2"),
    ];
    for (fmt, codes, name) in formats {
        let mut refused = 0usize;
        for elem in 0..codes {
            assert!(
                decode_scaled(fmt, elem as u8, 0xff).is_err(),
                "{name} elem {elem} accepted NaN scale"
            );
            refused += 1;
        }
        println!("{name} NaN-scale refused: {refused}/{codes}");
        assert_eq!(refused, codes as usize);
    }
}

//! Exact conversions: every finite value of the low-precision neural-net
//! formats into `Dyadic`. These are the *only* places a float bit pattern
//! enters the crate, and each decode is a bit decomposition — the arithmetic
//! never sees a float.
//!
//! Format definitions cross-referenced against the fleet sibling crate
//! `nvfp4-codec` v0.1.0 (`e2m1.rs`, `e4m3.rs`, `fp6.rs`) and against
//! `exact_fp16_check.py` (xhw witness); the tables below are *self-contained
//! mirrors*, not dependencies.

use crate::dyadic::{Dyadic, Error};

/// 2 * E2M1 magnitude grid, exactly the `EA` table of
/// `~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/exact_fp16_check.py:6` and
/// `2 * nvfp4_codec::e2m1::GRID` (`e2m1.rs:11`: 0, 0.5, 1, 1.5, 2, 3, 4, 6).
/// Doubling keeps everything integral; here we store it as mantissa with
/// exp = -1 instead.
pub const E2M1_MAG2: [u8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

/// E2M3 code -> E4M3 byte, fleet-proven exact embedding (64/64,
/// groundbreaking-experiments.md §10). Mirror of
/// `nvfp4_codec::fp6::E2M3_TO_E4M3` (cross-checked in `tests/exhaustive.rs`
/// against this crate's own `exact_e4m3_code` downcast — a wrong literal
/// cannot survive).
pub const E2M3_TO_E4M3: [u8; 64] = [
    0x00, 0x20, 0x28, 0x2c, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f,
    0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f,
    0x80, 0xa0, 0xa8, 0xac, 0xb0, 0xb2, 0xb4, 0xb6, 0xb8, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf,
    0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf,
];

/// E3M2 code -> E4M3 byte, exact embedding. Mirror of
/// `nvfp4_codec::fp6::E3M2_TO_E4M3` (§10).
pub const E3M2_TO_E4M3: [u8; 64] = [
    0x00, 0x18, 0x20, 0x24, 0x28, 0x2a, 0x2c, 0x2e, 0x30, 0x32, 0x34, 0x36, 0x38, 0x3a, 0x3c, 0x3e,
    0x40, 0x42, 0x44, 0x46, 0x48, 0x4a, 0x4c, 0x4e, 0x50, 0x52, 0x54, 0x56, 0x58, 0x5a, 0x5c, 0x5e,
    0x80, 0x98, 0xa0, 0xa4, 0xa8, 0xaa, 0xac, 0xae, 0xb0, 0xb2, 0xb4, 0xb6, 0xb8, 0xba, 0xbc, 0xbe,
    0xc0, 0xc2, 0xc4, 0xc6, 0xc8, 0xca, 0xcc, 0xce, 0xd0, 0xd2, 0xd4, 0xd6, 0xd8, 0xda, 0xdc, 0xde,
];

/// IEEE-754 binary16 (FP16): `[15]=sign [14..10]=exp(bias 15) [9..0]=mant`.
pub fn from_f16(bits: u16) -> Result<Dyadic, Error> {
    let b = bits as u32;
    let e = (b >> 10) & 0x1f;
    let m = b & 0x3ff;
    if e == 0x1f {
        return Err(Error::NonFinite); // inf (m==0) / nan
    }
    let mag = if e == 0 {
        Dyadic::new(m as i128, -24)? // denorm m * 2^-24
    } else {
        Dyadic::new((1024 | m) as i128, e as i32 - 25)? // (1+M/1024)*2^(E-15)
    };
    Ok(if b & 0x8000 != 0 { mag.neg() } else { mag })
}

/// bfloat16: `[15]=sign [14..7]=exp(bias 127) [6..0]=mant`.
pub fn from_bf16(bits: u16) -> Result<Dyadic, Error> {
    let b = bits as u32;
    let e = (b >> 7) & 0xff;
    let m = b & 0x7f;
    if e == 0xff {
        return Err(Error::NonFinite);
    }
    let mag = if e == 0 {
        Dyadic::new(m as i128, -133)? // denorm m * 2^-133
    } else {
        Dyadic::new((128 | m) as i128, e as i32 - 134)?
    };
    Ok(if b & 0x8000 != 0 { mag.neg() } else { mag })
}

/// IEEE-754 binary32 raw bits (an f32's `to_bits()`).
pub fn from_f32_bits(bits: u32) -> Result<Dyadic, Error> {
    let e = (bits >> 23) & 0xff;
    let m = bits & 0x7f_ffff;
    if e == 0xff {
        return Err(Error::NonFinite);
    }
    let mag = if e == 0 {
        Dyadic::new(m as i128, -149)? // denorm m * 2^-149
    } else {
        Dyadic::new((0x80_0000 | m) as i128, e as i32 - 150)?
    };
    Ok(if bits & 0x8000_0000 != 0 {
        mag.neg()
    } else {
        mag
    })
}

/// Convenience: same as [`from_f32_bits`] but spelled with an f32.
pub fn from_f32(v: f32) -> Result<Dyadic, Error> {
    from_f32_bits(v.to_bits())
}

/// IEEE-754 binary64 raw bits.
pub fn from_f64_bits(bits: u64) -> Result<Dyadic, Error> {
    let e = (bits >> 52) & 0x7ff;
    let m = bits & 0xf_ffff_ffff_ffff;
    if e == 0x7ff {
        return Err(Error::NonFinite);
    }
    let mag = if e == 0 {
        Dyadic::new(m as i128, -1074)? // denorm m * 2^-1074
    } else {
        Dyadic::new((0x10_0000_0000_0000 | m) as i128, e as i32 - 1075)?
    };
    Ok(if bits & (1 << 63) != 0 {
        mag.neg()
    } else {
        mag
    })
}

/// Convenience: same as [`from_f64_bits`] but spelled with an f64.
pub fn from_f64(v: f64) -> Result<Dyadic, Error> {
    from_f64_bits(v.to_bits())
}

/// OCP/NVIDIA FP8 E4M3 (`__nv_fp8_e4m3`, `nvfp4-codec::e4m3::decode`): byte
/// `[7]=sign [6..3]=exp(bias 7) [2..0]=mant`; `0x7F`/`0xFF` are the NaN slots
/// (no infinities). Denorm `m/8 * 2^-6`, normal `(1 + m/8) * 2^(E-7)`,
/// max finite 448.
pub fn from_e4m3(byte: u8) -> Result<Dyadic, Error> {
    let mag = byte & 0x7f;
    if mag == 0x7f {
        return Err(Error::NonFinite); // NaN slot, nvfp4-codec/src/e4m3.rs:20
    }
    let e = (mag >> 3) as i32;
    let m = (mag & 7) as i128;
    let d = if e == 0 {
        Dyadic::new(m, -9)? // m * 2^-9 (min denorm 2^-9)
    } else {
        Dyadic::new(8 | m, e - 10)? // (8+m) * 2^(E-10)
    };
    Ok(if byte & 0x80 != 0 { d.neg() } else { d })
}

/// OCP/NVIDIA FP8 E5M2: byte `[7]=sign [6..2]=exp(bias 15) [1..0]=mant`;
/// `0x7C` = inf, `0x7D..0x7F` = NaN (and sign mirrors). Denorm `m * 2^-16`,
/// normal `(4+m) * 2^(E-17)`, max finite `0x7B` = 57344.
pub fn from_e5m2(byte: u8) -> Result<Dyadic, Error> {
    let mag = byte & 0x7f;
    if mag >= 0x7c {
        return Err(Error::NonFinite); // inf / NaN band
    }
    let e = (mag >> 2) as i32;
    let m = (mag & 3) as i128;
    let d = if e == 0 {
        Dyadic::new(m, -16)?
    } else {
        Dyadic::new(4 | m, e - 17)?
    };
    Ok(if byte & 0x80 != 0 { d.neg() } else { d })
}

/// NVFP4 element code (E2M1, 4 bits): `[3]=sign [2..0]=magnitude`. All 16
/// codes are finite (`0x8` is `-0`, folded to zero, harness parity —
/// nvfp4-codec/src/e2m1.rs:68). Layout parity with the xhw dump:
/// low nibble is even k, high nibble odd k (`nib2i`, exact_fp16_check.py:8).
pub fn from_e2m1(code: u8) -> Dyadic {
    let c = code & 0xf;
    let d = Dyadic::new_unchecked(E2M1_MAG2[(c & 7) as usize] as i128, -1);
    if c & 8 != 0 {
        d.neg()
    } else {
        d
    }
}

/// FP6 E2M3 (`cuda_fp6.h` parity, nvfp4-codec/src/fp6.rs): code
/// `[5]=sign [4..3]=exp(bias 1) [2..0]=mant`. All 64 codes finite.
/// Denorm `m * 2^-3`, normal `(8+m) * 2^(E-4)`; min denorm 2^-3, max 7.5.
pub fn from_e2m3(code: u8) -> Dyadic {
    let c = code & 0x3f;
    let e = ((c >> 3) & 0x3) as i32;
    let m = (c & 7) as i128;
    let d = if e == 0 {
        Dyadic::new_unchecked(m, -3)
    } else {
        Dyadic::new_unchecked(8 | m, e - 4)
    };
    if c & 0x20 != 0 {
        d.neg()
    } else {
        d
    }
}

/// FP6 E3M2 (nvfp4-codec/src/fp6.rs): code `[5]=sign [4..2]=exp(bias 3)
/// [1..0]=mant`. All 64 codes finite. Denorm `m * 2^-4`, normal
/// `(4+m) * 2^(E-5)`; min denorm 2^-4, max 28.
pub fn from_e3m2(code: u8) -> Dyadic {
    let c = code & 0x3f;
    let e = ((c >> 2) & 0x7) as i32;
    let m = (c & 3) as i128;
    let d = if e == 0 {
        Dyadic::new_unchecked(m, -4)
    } else {
        Dyadic::new_unchecked(4 | m, e - 5)
    };
    if c & 0x20 != 0 {
        d.neg()
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_bits() {
        assert_eq!(from_f16(0x3C00).unwrap(), Dyadic::ONE); // 1.0
        assert_eq!(from_f16(0x3800).unwrap(), Dyadic::new(1, -1).unwrap()); // 0.5
        assert_eq!(from_f16(0xBC00).unwrap(), Dyadic::new(-1, 0).unwrap()); // -1.0
        assert_eq!(from_f16(0x0001).unwrap(), Dyadic::new(1, -24).unwrap()); // min denorm
        assert_eq!(from_f16(0x7BFF).unwrap(), Dyadic::new(2047, 5).unwrap()); // 65504
        assert!(from_f16(0x7C00).is_err()); // inf
        assert!(from_f16(0x7E00).is_err()); // nan
        assert_eq!(from_f16(0x8000).unwrap(), Dyadic::ZERO); // -0 folds to +0
    }

    #[test]
    fn e4m3_grid() {
        assert_eq!(from_e4m3(0x00).unwrap(), Dyadic::ZERO);
        assert_eq!(from_e4m3(0x01).unwrap(), Dyadic::new(1, -9).unwrap()); // min denorm
        assert_eq!(from_e4m3(0x08).unwrap(), Dyadic::pow2(-6)); // min normal
        assert_eq!(from_e4m3(0x7E).unwrap(), Dyadic::new(7, 6).unwrap()); // 448
        assert_eq!(from_e4m3(0xFE).unwrap(), Dyadic::new(-7, 6).unwrap()); // -448
        assert!(from_e4m3(0x7F).is_err());
        assert!(from_e4m3(0xFF).is_err());
    }

    #[test]
    fn e5m2_grid() {
        assert_eq!(from_e5m2(0x01).unwrap(), Dyadic::new(1, -16).unwrap());
        assert_eq!(from_e5m2(0x04).unwrap(), Dyadic::pow2(-14)); // min normal
        assert_eq!(from_e5m2(0x7B).unwrap(), Dyadic::new(7, 13).unwrap()); // 57344
        assert!(from_e5m2(0x7C).is_err()); // inf
        assert!(from_e5m2(0x7D).is_err()); // nan
    }

    #[test]
    fn e2m1_grid() {
        // 2*GRID == E2M1_MAG2; values 0, .5, 1, 1.5, 2, 3, 4, 6
        let grid = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (i, g) in grid.iter().enumerate() {
            let d = from_e2m1(i as u8);
            let expect = Dyadic::new((*g * 2.0) as i32 as i128, -1).unwrap();
            assert_eq!(d, expect, "code {}", i);
        }
        assert_eq!(from_e2m1(8), Dyadic::ZERO); // -0 folds
        assert_eq!(from_e2m1(0xF), Dyadic::new(-6, 0).unwrap()); // -6
    }

    #[test]
    fn fp6_grids() {
        // E2M3: 0, 1/8..7/8 (denorm), 1..7.5; extremes from §10
        assert_eq!(from_e2m3(0x01), Dyadic::new(1, -3).unwrap()); // min denorm 2^-3
        assert_eq!(from_e2m3(0x08), Dyadic::ONE); // min normal 1.0
        assert_eq!(from_e2m3(0x1F), Dyadic::new(15, -1).unwrap()); // 7.5
                                                                   // E3M2: min denorm 2^-4, min normal 0.25, max 28
        assert_eq!(from_e3m2(0x01), Dyadic::new(1, -4).unwrap());
        assert_eq!(from_e3m2(0x04), Dyadic::new(1, -2).unwrap());
        assert_eq!(from_e3m2(0x1F), Dyadic::new(7, 2).unwrap()); // 28
        assert_eq!(from_e3m2(0x3F), Dyadic::new(-7, 2).unwrap());
    }
}

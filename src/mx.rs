//! OCP MX v1.1 block-scale decode into exact dyadics.
//!
//! Spec authority: OCP Microscaling (MX) Specification Version 1.1,
//! document date 10/9/2026. Block size `k = 32`. Scale type UE8M0.
//! Element types: FP4 E2M1, FP6 E2M3/E3M2, FP8 E4M3/E5M2.
//!
//! §5.1: if the scale is NaN, every value in the block is NaN and the
//! element encodings are ignored. This crate carries only finite values,
//! so a NaN scale is [`Error::NonFinite`]. If an FP8 element is Inf or
//! NaN, the spec value is that element; this crate likewise refuses it.
//! When `|X * P|` exceeds binary32, §5.1 leaves the MX value
//! implementation-defined. This crate returns the exact dyadic product.
//!
//! §5.1 also says the physical layout of a block is not prescribed. This
//! crate names its packing:
//! - MXFP8: 32 bytes, element `i` at byte `i`.
//! - MXFP4: 16 bytes, element `2i` in the low nibble, element `2i+1` in
//!   the high nibble.
//! - MXFP6: 24 bytes, little-endian bitstream, element `i` in bits
//!   `[6i, 6i+6)`.
//!
//! Scales are stored separately, one UE8M0 byte per block.

use crate::dyadic::{Dyadic, Error};
use crate::format;

/// Scaling block size of every concrete OCP MX format in v1.1 Table 1.
pub const MX_BLOCK: usize = 32;

/// UE8M0 NaN encoding (`11111111`). A NaN scale makes every block value NaN.
pub const UE8M0_NAN: u8 = 0xff;

/// Element formats decoded by this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxFormat {
    /// MXFP4, element E2M1, 4 bits.
    Fp4,
    /// MXFP6, element E2M3, 6 bits.
    Fp6E2m3,
    /// MXFP6, element E3M2, 6 bits.
    Fp6E3m2,
    /// MXFP8, element E4M3, 8 bits.
    Fp8E4m3,
    /// MXFP8, element E5M2, 8 bits.
    Fp8E5m2,
}

impl MxFormat {
    /// Element width in bits.
    pub const fn elem_bits(self) -> usize {
        match self {
            MxFormat::Fp4 => 4,
            MxFormat::Fp6E2m3 | MxFormat::Fp6E3m2 => 6,
            MxFormat::Fp8E4m3 | MxFormat::Fp8E5m2 => 8,
        }
    }

    /// Packed bytes for one block of 32 elements.
    pub const fn packed_block_bytes(self) -> usize {
        (MX_BLOCK * self.elem_bits()) / 8
    }

    /// Packed bytes for one row of `k` elements. `k` must be a multiple of 32.
    pub const fn packed_row_bytes(self, k: usize) -> usize {
        (k * self.elem_bits()) / 8
    }
}

/// Decode one UE8M0 scale. Finite codes are `2^(code-127)`. `0xFF` is NaN.
pub fn decode_ue8m0(code: u8) -> Result<Dyadic, Error> {
    if code == UE8M0_NAN {
        return Err(Error::NonFinite);
    }
    Dyadic::new(1, code as i32 - 127)
}

/// Decode one unscaled element code.
pub fn decode_elem(fmt: MxFormat, code: u8) -> Result<Dyadic, Error> {
    match fmt {
        MxFormat::Fp4 => Ok(format::from_e2m1(code)),
        MxFormat::Fp6E2m3 => Ok(format::from_e2m3(code)),
        MxFormat::Fp6E3m2 => Ok(format::from_e3m2(code)),
        MxFormat::Fp8E4m3 => format::from_e4m3(code),
        MxFormat::Fp8E5m2 => format::from_e5m2(code),
    }
}

/// Decode one scaled MX value `X * P`. NaN scale or non-finite FP8 element
/// is [`Error::NonFinite`]. The product is exact; overflow is loud.
pub fn decode_scaled(fmt: MxFormat, elem: u8, scale: u8) -> Result<Dyadic, Error> {
    let x = decode_ue8m0(scale)?;
    let p = decode_elem(fmt, elem)?;
    p.mul(&x)
}

/// Extract element `i` from a packed block.
pub fn unpack_elem(fmt: MxFormat, packed: &[u8], i: usize) -> Result<u8, Error> {
    if i >= MX_BLOCK || packed.len() < fmt.packed_block_bytes() {
        return Err(Error::InvalidCode);
    }
    Ok(match fmt {
        MxFormat::Fp8E4m3 | MxFormat::Fp8E5m2 => packed[i],
        MxFormat::Fp4 => {
            let b = packed[i / 2];
            if i % 2 == 0 {
                b & 0x0f
            } else {
                b >> 4
            }
        }
        MxFormat::Fp6E2m3 | MxFormat::Fp6E3m2 => unpack_fp6(packed, i),
    })
}

fn unpack_fp6(packed: &[u8], i: usize) -> u8 {
    let bit = i * 6;
    let byte = bit / 8;
    let shift = bit % 8;
    let mut v = (packed[byte] as u16) >> shift;
    if shift > 2 {
        v |= (packed[byte + 1] as u16) << (8 - shift);
    }
    (v & 0x3f) as u8
}

/// Pack one FP6 element into a little-endian bitstream block.
pub fn pack_fp6_elem(packed: &mut [u8], i: usize, code: u8) {
    let bit = i * 6;
    let byte = bit / 8;
    let shift = bit % 8;
    let c = (code & 0x3f) as u16;
    let mut window = packed[byte] as u16;
    if byte + 1 < packed.len() {
        window |= (packed[byte + 1] as u16) << 8;
    }
    let mask = !(0x3fu16 << shift);
    window = (window & mask) | (c << shift);
    packed[byte] = window as u8;
    if shift > 2 && byte + 1 < packed.len() {
        packed[byte + 1] = (window >> 8) as u8;
    }
}

/// Decode one packed block of 32 elements with a shared UE8M0 scale.
pub fn decode_block(
    fmt: MxFormat,
    scale: u8,
    packed: &[u8],
    out: &mut [Dyadic],
) -> Result<(), Error> {
    if out.len() < MX_BLOCK || packed.len() < fmt.packed_block_bytes() {
        return Err(Error::InvalidCode);
    }
    // NaN scale: every value is NaN, element encodings ignored.
    if scale == UE8M0_NAN {
        return Err(Error::NonFinite);
    }
    let mut i = 0;
    while i < MX_BLOCK {
        let code = unpack_elem(fmt, packed, i)?;
        out[i] = decode_scaled(fmt, code, scale)?;
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_unit_and_nan() {
        assert_eq!(decode_ue8m0(127).unwrap(), Dyadic::ONE);
        assert_eq!(decode_ue8m0(128).unwrap(), Dyadic::new(1, 1).unwrap());
        assert_eq!(decode_ue8m0(0).unwrap(), Dyadic::pow2(-127));
        assert_eq!(decode_ue8m0(0xfe).unwrap(), Dyadic::pow2(127));
        assert_eq!(decode_ue8m0(0xff), Err(Error::NonFinite));
    }

    #[test]
    fn scaled_fp4_unit() {
        // E2M1 code 2 = 1.0, scale 127 = 1.0
        assert_eq!(decode_scaled(MxFormat::Fp4, 2, 127).unwrap(), Dyadic::ONE);
        // code 1 = 0.5, scale 128 = 2.0 -> 1.0
        assert_eq!(decode_scaled(MxFormat::Fp4, 1, 128).unwrap(), Dyadic::ONE);
        assert_eq!(decode_scaled(MxFormat::Fp4, 2, 0xff), Err(Error::NonFinite));
    }

    #[test]
    fn nan_scale_ignores_elements() {
        let packed = [0xffu8; 32];
        let mut out = [Dyadic::ZERO; 32];
        assert_eq!(
            decode_block(MxFormat::Fp8E4m3, 0xff, &packed, &mut out),
            Err(Error::NonFinite)
        );
    }

    #[test]
    fn fp6_pack_roundtrip() {
        let mut packed = [0u8; 24];
        for i in 0..32 {
            pack_fp6_elem(&mut packed, i, (i as u8) & 0x3f);
        }
        for i in 0..32 {
            assert_eq!(
                unpack_elem(MxFormat::Fp6E2m3, &packed, i).unwrap(),
                (i as u8) & 0x3f
            );
        }
    }
}

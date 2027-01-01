//! Exact dots and the NVFP4 GEMM recompute — the certificate path.
//!
//! This is the crate form of the fleet's cross-hardware exactness witness
//! (`~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/exact_fp16_check.py`): the
//! quantized GEMM operands are decoded into `Dyadic` without any floating
//! arithmetic, the dot and the global scale are applied exactly, and the
//! result is correctly rounded to FP16. The digest of those recomputed FP16
//! bits was bit-identical across Thor CPU and the UNO Q board
//! (`sha256_D_exact = 296de0d0...`, PROVENANCE.md).

use crate::downcast;
use crate::dyadic::{Dyadic, Error};
use crate::format;
use crate::mx::{self, MxFormat};
use crate::sha256;

/// Everything that can go wrong on the batch path. Loud, never silent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GemmError {
    /// Slice lengths disagree with the declared dimensions.
    BadSize {
        /// Which buffer failed.
        what: &'static str,
        /// Required element count.
        need: usize,
        /// Observed element count.
        got: usize,
    },
    /// K must be a multiple of 16 (NVFP4 block-scale granularity).
    BadK,
    /// K must be a positive multiple of 32 (OCP MX block size).
    BadMxK,
    /// Propagated exactness/finite error from [`crate::dyadic`].
    Exact(Error),
}

impl core::fmt::Display for GemmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GemmError::BadSize { what, need, got } => {
                write!(f, "{}: need {} elements, got {}", what, need, got)
            }
            GemmError::BadK => f.write_str("K must be a positive multiple of 16"),
            GemmError::BadMxK => f.write_str("K must be a positive multiple of 32"),
            GemmError::Exact(e) => write!(f, "exact arithmetic: {}", e),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for GemmError {}

impl From<Error> for GemmError {
    fn from(e: Error) -> Self {
        GemmError::Exact(e)
    }
}

/// `sum_i a[i] * b[i]`, exactly. Requires equal lengths; no float, no
/// rounding, no reordering bias (order IS the caller's summation order, and
/// the result is order-independent because every partial value is exact).
pub fn exact_dot(a: &[Dyadic], b: &[Dyadic]) -> Result<Dyadic, GemmError> {
    if a.len() != b.len() {
        return Err(GemmError::BadSize {
            what: "dot operands",
            need: a.len(),
            got: b.len(),
        });
    }
    let mut acc = Dyadic::ZERO;
    let mut i = 0;
    while i < a.len() {
        let prod = a[i].mul(&b[i])?;
        acc = acc.add(&prod)?;
        i += 1;
    }
    Ok(acc)
}

/// NVFP4 GEMM operand set in the exact xhw/dory2 dump layout.
///
/// Layout facts (documented from `~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/dump/`
/// and `exact_fp16_check.py`; see PROVENANCE.md):
/// - `*_packed`: row-major `R x (K/2)` bytes; byte `[row*(K/2) + k/2]`,
///   **low nibble = even k**, high nibble = odd k (parity rule `nib2i`,
///   exact_fp16_check.py:8). Nibble = NVFP4 E2M1 code (`[3]`=sign, `[2..0]`=mag).
/// - `*_scale`: row-major `R x (K/16)` little-endian f32 bit patterns, one
///   ue4m3-grid scale per 16 elements; element k uses `scale[row*(K/16) + k/16]`.
///   The `B_scale.f32` dump file carries a documented 4080-byte tail bug —
///   [`Nvfp4Gemm::scales_from_le_bytes`] asserts the exact count and skips a
///   trailing 4080 bytes if present, refusing anything else.
/// - Output `D`: column-major `M x N` f16 bit patterns, element `(m,n)` at
///   index `m + n*M` (exact_fp16_check.py:73).
/// - `alpha_bits`: the f32 global scale as raw bits (`gscale_bits` in
///   `meta.txt`; `0x38d86186` for the dory2 witness).
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4Gemm<'a> {
    /// A-side packed nibbles, row-major M x (K/2) bytes.
    pub a_packed: &'a [u8],
    /// A-side block scales as raw f32 bit patterns, row-major M x (K/16).
    pub a_scale: &'a [u32],
    /// B-side packed nibbles, row-major N x (K/2) bytes.
    pub b_packed: &'a [u8],
    /// B-side block scales as raw f32 bit patterns, row-major N x (K/16).
    pub b_scale: &'a [u32],
    /// Global scale alpha as raw f32 bits (`gscale_bits` in meta.txt).
    pub alpha_bits: u32,
    /// Rows of A / output columns stride M.
    pub m: usize,
    /// Rows of B (output columns).
    pub n: usize,
    /// Reduction depth, multiple of 16.
    pub k: usize,
}

impl<'a> Nvfp4Gemm<'a> {
    /// Parse one packed f32 element stream (little-endian bytes), asserting
    /// the documented size contract (xhw B_scale tail bug handled).
    pub fn scales_from_le_bytes<'b>(
        what: &'static str,
        bytes: &'b [u8],
        count: usize,
    ) -> Result<(&'b [u8], usize), GemmError> {
        let exact = count * 4;
        if bytes.len() == exact {
            Ok((bytes, 0))
        } else if bytes.len() == exact + 4080 {
            // documented B_scale.f32 tail bug: skip, never interpret
            Ok((&bytes[..exact], 4080))
        } else {
            Err(GemmError::BadSize {
                what,
                need: exact,
                got: bytes.len(),
            })
        }
    }

    /// Validate every buffer against (M, N, K).
    pub fn check_sizes(&self) -> Result<(), GemmError> {
        if self.k == 0 || self.k % 16 != 0 || self.m == 0 || self.n == 0 {
            return Err(GemmError::BadK);
        }
        let need = |what: &'static str, got: usize, need: usize| -> Result<(), GemmError> {
            if got < need {
                Err(GemmError::BadSize { what, need, got })
            } else {
                Ok(())
            }
        };
        need("a_packed", self.a_packed.len(), self.m * self.k / 2)?;
        need("b_packed", self.b_packed.len(), self.n * self.k / 2)?;
        need("a_scale", self.a_scale.len(), self.m * self.k / 16)?;
        need("b_scale", self.b_scale.len(), self.n * self.k / 16)?;
        Ok(())
    }

    /// Decode row `r` of the A side into `out` (len >= K).
    pub fn decode_row(
        packed: &[u8],
        scales: &[u32],
        row: usize,
        k: usize,
        out: &mut [Dyadic],
    ) -> Result<(), GemmError> {
        if out.len() < k {
            return Err(GemmError::BadSize {
                what: "decode scratch",
                need: k,
                got: out.len(),
            });
        }
        let base = row * (k / 2);
        let sbase = row * (k / 16);
        let mut kk = 0;
        while kk < k {
            let byte = packed[base + kk / 2];
            let code = if kk % 2 == 0 { byte & 0xf } else { byte >> 4 };
            let e = format::from_e2m1(code);
            let s = format::from_f32_bits(scales[sbase + kk / 16])?;
            out[kk] = e.mul(&s)?;
            kk += 1;
        }
        Ok(())
    }

    /// Recompute the whole `M x N` output EXACTLY as FP16 bit patterns
    /// (column-major, index `m + n*M`), with the global scale folded in.
    ///
    /// Buffers: `a_dec` >= M*K decoded A elements (pre-decoded once),
    /// `scratch` >= K for each B row, `out` >= M*N.
    /// Returns (outputs, inexact_downcasts) counts.
    pub fn recompute_f16(
        &self,
        a_dec: &mut [Dyadic],
        scratch: &mut [Dyadic],
        out: &mut [u16],
    ) -> Result<GemmSummary, GemmError> {
        self.check_sizes()?;
        let need_out = self.m * self.n;
        if out.len() < need_out {
            return Err(GemmError::BadSize {
                what: "out",
                need: need_out,
                got: out.len(),
            });
        }
        if a_dec.len() < self.m * self.k {
            return Err(GemmError::BadSize {
                what: "a_dec",
                need: self.m * self.k,
                got: a_dec.len(),
            });
        }
        let alpha = format::from_f32_bits(self.alpha_bits)?;
        for r in 0..self.m {
            Self::decode_row(
                self.a_packed,
                self.a_scale,
                r,
                self.k,
                &mut a_dec[r * self.k..],
            )?;
        }
        let mut inexact = 0usize;
        for col in 0..self.n {
            Self::decode_row(self.b_packed, self.b_scale, col, self.k, scratch)?;
            for row in 0..self.m {
                let dot = exact_dot(&a_dec[row * self.k..row * self.k + self.k], scratch)?;
                let scaled = dot.mul(&alpha)?;
                let r16 = downcast::to_f16(&scaled);
                if r16.inexact {
                    inexact += 1;
                }
                out[row + col * self.m] = r16.value;
            }
        }
        Ok(GemmSummary {
            outputs: need_out,
            inexact,
        })
    }

    /// True iff every scale bit pattern sits exactly on the FP8-E4M3 grid
    /// (the contract the dory2 dump obeys; asserted in `tests/kat_real.rs`).
    pub fn scales_on_e4m3_grid(scales: &[u32]) -> bool {
        scales.iter().all(|&b| {
            format::from_f32_bits(b)
                .map(|d| downcast::exact_e4m3(&d).is_some())
                .unwrap_or(false)
        })
    }
}

/// Counts from a recompute run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GemmSummary {
    /// Number of FP16 outputs produced.
    pub outputs: usize,
    /// Count of downcasts that were not exactly representable in FP16 (normal — the
    /// GEMM value set is denser than FP16; the point is that the rounding is
    /// *provably correct*, matching the device bit-for-bit where the device
    /// itself is correct).
    pub inexact: usize,
}

/// Canonical digest stream: little-endian FP16 bit patterns of the recomputed
/// D (exactly the `struct.pack('<%dH', ...)` byte order of the xhw witness).
pub fn f16_bits_to_le_bytes(bits: &[u16], out: &mut [u8]) {
    debug_assert_eq!(out.len(), bits.len() * 2);
    for (o, b) in out.chunks_exact_mut(2).zip(bits) {
        o.copy_from_slice(&b.to_le_bytes());
    }
}

/// sha256 over the canonical digest stream of recomputed FP16 bits.
pub fn digest_f16(bits: &[u16]) -> [u8; 32] {
    let mut h = sha256::Sha256::new();
    for b in bits {
        h.update(&b.to_le_bytes());
    }
    let mut out = [0u8; 32];
    h.finish(&mut out);
    out
}

/// OCP MX block GEMM. Elements and UE8M0 scales are decoded exactly,
/// the dot is exact, and the result is correctly rounded to FP16.
/// Output layout matches [`Nvfp4Gemm`]: column-major, index `m + n*M`.
/// Packing is the packing named in [`crate::mx`].
#[derive(Clone, Copy, Debug)]
pub struct MxGemm<'a> {
    /// Element format.
    pub fmt: MxFormat,
    /// A-side packed elements, row-major M rows.
    pub a_packed: &'a [u8],
    /// A-side UE8M0 scales, row-major M x (K/32).
    pub a_scale: &'a [u8],
    /// B-side packed elements, row-major N rows.
    pub b_packed: &'a [u8],
    /// B-side UE8M0 scales, row-major N x (K/32).
    pub b_scale: &'a [u8],
    /// Rows of A / output columns stride M.
    pub m: usize,
    /// Rows of B (output columns).
    pub n: usize,
    /// Reduction depth, multiple of 32.
    pub k: usize,
}

impl<'a> MxGemm<'a> {
    /// Validate every buffer against (M, N, K) and the named packing.
    pub fn check_sizes(&self) -> Result<(), GemmError> {
        if self.k == 0 || self.k % mx::MX_BLOCK != 0 || self.m == 0 || self.n == 0 {
            return Err(GemmError::BadMxK);
        }
        let need = |what: &'static str, got: usize, need: usize| -> Result<(), GemmError> {
            if got < need {
                Err(GemmError::BadSize { what, need, got })
            } else {
                Ok(())
            }
        };
        let blocks = self.k / mx::MX_BLOCK;
        need(
            "a_packed",
            self.a_packed.len(),
            self.m * self.fmt.packed_row_bytes(self.k),
        )?;
        need(
            "b_packed",
            self.b_packed.len(),
            self.n * self.fmt.packed_row_bytes(self.k),
        )?;
        need("a_scale", self.a_scale.len(), self.m * blocks)?;
        need("b_scale", self.b_scale.len(), self.n * blocks)?;
        Ok(())
    }

    /// Decode one row of `k` scaled MX elements into `out`.
    pub fn decode_row(
        fmt: MxFormat,
        packed: &[u8],
        scales: &[u8],
        row: usize,
        k: usize,
        out: &mut [Dyadic],
    ) -> Result<(), GemmError> {
        if out.len() < k {
            return Err(GemmError::BadSize {
                what: "decode scratch",
                need: k,
                got: out.len(),
            });
        }
        let blocks = k / mx::MX_BLOCK;
        let row_bytes = fmt.packed_row_bytes(k);
        let pbase = row * row_bytes;
        let sbase = row * blocks;
        let mut b = 0;
        while b < blocks {
            let scale = scales[sbase + b];
            let p0 = pbase + b * fmt.packed_block_bytes();
            let packed_block = &packed[p0..p0 + fmt.packed_block_bytes()];
            mx::decode_block(fmt, scale, packed_block, &mut out[b * mx::MX_BLOCK..])?;
            b += 1;
        }
        Ok(())
    }

    /// Recompute the whole `M x N` output as FP16 bit patterns.
    pub fn recompute_f16(
        &self,
        a_dec: &mut [Dyadic],
        scratch: &mut [Dyadic],
        out: &mut [u16],
    ) -> Result<GemmSummary, GemmError> {
        self.check_sizes()?;
        let need_out = self.m * self.n;
        if out.len() < need_out {
            return Err(GemmError::BadSize {
                what: "out",
                need: need_out,
                got: out.len(),
            });
        }
        if a_dec.len() < self.m * self.k {
            return Err(GemmError::BadSize {
                what: "a_dec",
                need: self.m * self.k,
                got: a_dec.len(),
            });
        }
        for r in 0..self.m {
            Self::decode_row(
                self.fmt,
                self.a_packed,
                self.a_scale,
                r,
                self.k,
                &mut a_dec[r * self.k..],
            )?;
        }
        let mut inexact = 0usize;
        for col in 0..self.n {
            Self::decode_row(self.fmt, self.b_packed, self.b_scale, col, self.k, scratch)?;
            for row in 0..self.m {
                let dot = exact_dot(&a_dec[row * self.k..row * self.k + self.k], scratch)?;
                let r16 = downcast::to_f16(&dot);
                if r16.inexact {
                    inexact += 1;
                }
                out[row + col * self.m] = r16.value;
            }
        }
        Ok(GemmSummary {
            outputs: need_out,
            inexact,
        })
    }
}

/// Signed-ordered ULP distance between two FP16 bit patterns (matches
/// `ulp_dist` in exact_fp16_check.py:38; NaN/inf participate as codes).
pub fn ulp_dist_f16(a: u16, b: u16) -> u32 {
    let ia = if a & 0x8000 != 0 {
        -((a & 0x7fff) as i32)
    } else {
        0x8000 + a as i32
    };
    let ib = if b & 0x8000 != 0 {
        -((b & 0x7fff) as i32)
    } else {
        0x8000 + b as i32
    };
    (ia - ib).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(x: i128, e: i32) -> Dyadic {
        Dyadic::new(x, e).unwrap()
    }

    #[test]
    fn dot_exact_no_float() {
        // 0.5*0.5 + 0.25*0.25 + ... order-independent: 1/4+1/16+1/64
        let a = [d(1, -1), d(1, -2), d(1, -3)];
        let b = [d(1, -1), d(1, -2), d(1, -3)];
        assert_eq!(exact_dot(&a, &b).unwrap(), d(21, -6));
        // classic float poison: 0.1-style chains can't exist; 0.5+0.25+... never drifts
        let v = [Dyadic::new(1, -1).unwrap(); 64];
        let s = exact_dot(&v, &v).unwrap();
        assert_eq!(s, Dyadic::new(1, 4).unwrap()); // 64 * 2^-2 = 16
    }

    #[test]
    fn tiny_gemm_hand_computed() {
        // M=1,N=1,K=16: A = [e2m1 code 1 (=0.5) x16], scale A = f32 2.0;
        // B = [code 2 (=1.0) x16], scale B = f32 4.0; alpha = 1.0
        // dot = 16 * (0.5*2) * (1.0*4) = 64
        let mut a_packed = [0u8; 8];
        a_packed.iter_mut().for_each(|b| *b = 0x11); // both nibbles code 1
        let mut b_packed = [0u8; 8];
        b_packed.iter_mut().for_each(|b| *b = 0x22); // code 2 = 1.0
        let a_scale = [2.0f32.to_bits(); 1];
        let b_scale = [4.0f32.to_bits(); 1];
        let g = Nvfp4Gemm {
            a_packed: &a_packed,
            a_scale: &a_scale,
            b_packed: &b_packed,
            b_scale: &b_scale,
            alpha_bits: 1.0f32.to_bits(),
            m: 1,
            n: 1,
            k: 16,
        };
        let mut a_dec = [Dyadic::ZERO; 16];
        let mut scratch = [Dyadic::ZERO; 16];
        let mut out = [0u16; 1];
        g.recompute_f16(&mut a_dec, &mut scratch, &mut out).unwrap();
        assert_eq!(out[0], 0x5400); // FP16 64.0
    }

    #[test]
    fn scale_tail_contract() {
        let v = Nvfp4Gemm::scales_from_le_bytes("B_scale.f32", &[0u8; 16], 4);
        assert_eq!(v.unwrap(), (&[0u8; 16][..], 0));
        let tail = [0u8; 16 + 4080];
        let (head, skipped) = Nvfp4Gemm::scales_from_le_bytes("B_scale.f32", &tail, 4).unwrap();
        assert_eq!((head.len(), skipped), (16, 4080));
        assert!(Nvfp4Gemm::scales_from_le_bytes("x", &[0u8; 20], 4).is_err());
    }

    #[test]
    fn digest_stability() {
        let bits = [0x3c00u16, 0x3800]; // 1.0, 0.5
        let h = digest_f16(&bits);
        let direct = sha256::sha256(&[0x00, 0x3c, 0x00, 0x38]);
        assert_eq!(h, direct);
    }
}

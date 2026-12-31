//! The core exact type: a dyadic rational `mant * 2^exp` in normalized form.
//!
//! Representation: `mant: i128`, `exp: i32`, value = `mant · 2^exp`.
//! Normal form: `mant == 0` (canonical zero, always `exp == 0`) or `mant` odd.
//! Every finite value of every format this crate converts (f16, bf16, f32,
//! f64, fp8-e4m3, fp8-e5m2, nvfp4-e2m1, fp6-e2m3, fp6-e3m2) is a dyadic
//! rational with `|mant| ≤ 2^52`, so 127 significand bits is generous headroom
//! for products and long sums; overflow is always a *loud* [`Error`], never a
//! silent wrap (fleet rule: failures must be observable, §11 of
//! groundbreaking-experiments.md).
//!
//! No floating-point value is produced or consumed inside the arithmetic path.

/// Exact dyadic rational `mant · 2^exp`, normalized (odd mantissa).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Dyadic {
    mant: i128,
    exp: i32,
}

/// All failure modes of the exact path. Every one is loud by design.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The source bit pattern encodes +Inf, -Inf or NaN; this crate carries
    /// only finite values.
    NonFinite,
    /// The exact result needs more than 127 significand bits (or the exponent
    /// leaves the i32 range). The operand is refused; nothing is rounded.
    Overflow,
    /// Division by an integer that is not a power of two (exactness would be
    /// lost).
    NotAPowerOfTwo,
    /// A format code is not valid for that format (reserved / NaN slot).
    InvalidCode,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NonFinite => f.write_str("input is Inf/NaN (not finite)"),
            Error::Overflow => f.write_str("exact result exceeds 127-bit significand"),
            Error::NotAPowerOfTwo => f.write_str("divisor is not a power of two"),
            Error::InvalidCode => f.write_str("invalid code for this format"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Exactness verdict returned by every downcast: the correctly rounded
/// (round-half-even) target plus whether the value was inexact there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rounded<T> {
    /// The target-format bit pattern (or code).
    pub value: T,
    /// `true` iff `self` is not exactly equal to the decoded target value.
    pub inexact: bool,
    /// `true` iff the rounded magnitude overflowed to the format's infinity
    /// (f16/f32/f64/bf16 patterns; e4m3/e5m2 exact-only APIs return
    /// `Err(Overflow)` instead and never set this).
    pub overflow: bool,
}

impl Dyadic {
    /// The exact zero.
    pub const ZERO: Dyadic = Dyadic { mant: 0, exp: 0 };
    /// The exact one.
    pub const ONE: Dyadic = Dyadic { mant: 1, exp: 0 };

    /// Build and normalize `mant · 2^exp`.
    ///
    /// Fails only if normalizing would push the exponent outside `i32`
    /// (mant == 0 always yields the canonical zero).
    pub fn new(mant: i128, exp: i32) -> Result<Dyadic, Error> {
        if mant == 0 {
            return Ok(Dyadic::ZERO);
        }
        let t = mant.trailing_zeros();
        let exp = exp.checked_add(t as i32).ok_or(Error::Overflow)?;
        Ok(Dyadic {
            mant: mant >> t,
            exp,
        })
    }

    /// Exact value of an integer (normalized).
    pub fn from_int(i: i128) -> Dyadic {
        Dyadic::new_unchecked(i, 0)
    }

    /// `2^k` exactly.
    pub const fn pow2(k: i32) -> Dyadic {
        Dyadic { mant: 1, exp: k }
    }

    /// Normalized odd mantissa (`0` only for the canonical zero).
    pub const fn mantissa(&self) -> i128 {
        self.mant
    }
    /// Exponent of two in normal form.
    pub const fn exponent(&self) -> i32 {
        self.exp
    }
    /// True for the unique zero (`mant == 0`, canonical `exp == 0`).
    pub const fn is_zero(&self) -> bool {
        self.mant == 0
    }
    /// -1, 0, 1.
    pub const fn sign(&self) -> i8 {
        if self.mant == 0 {
            0
        } else if self.mant > 0 {
            1
        } else {
            -1
        }
    }

    /// Exact negation (inherent; `core::ops::Neg` delegates here).
    pub const fn neg(&self) -> Dyadic {
        Dyadic {
            mant: -self.mant,
            exp: self.exp,
        }
    }

    /// Exact multiply by `2^k` (just an exponent shift).
    pub fn mul_pow2(&self, k: i32) -> Result<Dyadic, Error> {
        Ok(Dyadic {
            mant: self.mant,
            exp: self.exp.checked_add(k).ok_or(Error::Overflow)?,
        })
    }

    /// Exact division by `2^k` (the only division this crate offers: dividing
    /// by anything else would forfeit exactness).
    pub fn div_pow2(&self, k: i32) -> Result<Dyadic, Error> {
        self.mul_pow2(k.checked_neg().ok_or(Error::Overflow)?)
    }

    /// `self + other`, exactly, or [`Error::Overflow`] if the aligned sum needs
    /// more than 127 bits. No rounding path exists.
    pub fn add(&self, other: &Dyadic) -> Result<Dyadic, Error> {
        if self.mant == 0 {
            return Ok(*other);
        }
        if other.mant == 0 {
            return Ok(*self);
        }
        let e = self.exp.min(other.exp);
        let s1 = (self.exp - e) as u32;
        let s2 = (other.exp - e) as u32;
        let a = shift_ok(self.mant, s1)?;
        let b = shift_ok(other.mant, s2)?;
        let m = a.checked_add(b).ok_or(Error::Overflow)?;
        Ok(Dyadic::new_unchecked(m, e))
    }

    /// `self - other`, exactly.
    pub fn sub(&self, other: &Dyadic) -> Result<Dyadic, Error> {
        self.add(&other.neg())
    }

    /// `self * other`, exactly.
    pub fn mul(&self, other: &Dyadic) -> Result<Dyadic, Error> {
        let m = self.mant.checked_mul(other.mant).ok_or(Error::Overflow)?;
        let e = self.exp.checked_add(other.exp).ok_or(Error::Overflow)?;
        Ok(Dyadic::new_unchecked(m, e))
    }

    pub(crate) fn new_unchecked(mant: i128, exp: i32) -> Dyadic {
        if mant == 0 {
            return Dyadic::ZERO;
        }
        let t = mant.trailing_zeros();
        Dyadic {
            mant: mant >> t,
            exp: exp + t as i32,
        }
    }

    /// bit length of `|mant|` (0 for zero).
    #[allow(dead_code)] // kept as the inductive cross-check for cmp/round paths
    pub(crate) fn bitlen(&self) -> u32 {
        if self.mant == 0 {
            0
        } else {
            128 - self.mant.abs().leading_zeros()
        }
    }

    pub(crate) const fn raw(&self) -> (i128, i32) {
        (self.mant, self.exp)
    }
}

fn shift_ok(m: i128, s: u32) -> Result<i128, Error> {
    if s >= 128 {
        return Err(Error::Overflow);
    }
    // |m| < 2^127; require |m << s| <= i128::MAX
    if m.abs().leading_zeros() <= s {
        return Err(Error::Overflow);
    }
    Ok(m << s)
}

impl core::ops::Add for Dyadic {
    type Output = Dyadic;
    /// Panics on [`Error::Overflow`].
    fn add(self, rhs: Dyadic) -> Dyadic {
        Dyadic::add(&self, &rhs).expect("dyadic-exact: addition overflow")
    }
}
impl core::ops::Sub for Dyadic {
    type Output = Dyadic;
    /// Panics on [`Error::Overflow`].
    fn sub(self, rhs: Dyadic) -> Dyadic {
        Dyadic::sub(&self, &rhs).expect("dyadic-exact: subtraction overflow")
    }
}
impl core::ops::Mul for Dyadic {
    type Output = Dyadic;
    /// Panics on [`Error::Overflow`].
    fn mul(self, rhs: Dyadic) -> Dyadic {
        Dyadic::mul(&self, &rhs).expect("dyadic-exact: multiplication overflow")
    }
}
impl core::ops::Neg for Dyadic {
    type Output = Dyadic;
    fn neg(self) -> Dyadic {
        Dyadic::neg(&self) // inherent, by path — no trait recursion
    }
}

// Total order: sign first, then magnitude via the dyadic "high bit" H =
// bitlen(|m|) + exp (values with equal H are compared on exactly aligned
// mantissas — alignment provably fits 127 bits because H equality bounds the
// exponent gap by the mantissa bit-length difference).
impl Ord for Dyadic {
    fn cmp(&self, other: &Dyadic) -> core::cmp::Ordering {
        use core::cmp::Ordering::*;
        let s = self.sign();
        let t = other.sign();
        if s != t {
            return s.cmp(&t);
        }
        if s == 0 {
            return Equal;
        }
        let ord = cmp_abs(self, other);
        if s < 0 {
            ord.reverse()
        } else {
            ord
        }
    }
}
impl PartialOrd for Dyadic {
    fn partial_cmp(&self, other: &Dyadic) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn cmp_abs(a: &Dyadic, b: &Dyadic) -> core::cmp::Ordering {
    let (m1, e1) = a.raw();
    let (m2, e2) = b.raw();
    let (m1, m2) = (m1.abs(), m2.abs());
    let bl1 = 128 - m1.leading_zeros();
    let bl2 = 128 - m2.leading_zeros();
    let h1 = bl1 as i64 + e1 as i64;
    let h2 = bl2 as i64 + e2 as i64;
    if h1 != h2 {
        return h1.cmp(&h2);
    }
    let d = e1 as i64 - e2 as i64; // = bl2 - bl1, so |d| < 127 and the shift fits
    if d >= 0 {
        (m1 << d as u32).cmp(&m2)
    } else {
        m1.cmp(&(m2 << (-d) as u32))
    }
}

/// Canonical exact byte serialization used by the digest helpers:
/// little-endian `i128` mantissa followed by little-endian `i32` exponent.
/// (The certificate stream for a GEMM output, however, is the packed target
/// format bits — see [`crate::gemm`] — matching the fleet xhw witness
/// convention `struct.pack('<%dH', ...)` from `exact_fp16_check.py`.)
pub const CANONICAL_BYTES: usize = 20;

impl Dyadic {
    /// Little-endian canonical bytes: mantissa (16) then exponent (4).
    pub fn to_canonical_bytes(&self, out: &mut [u8; CANONICAL_BYTES]) {
        out[..16].copy_from_slice(&self.mant.to_le_bytes());
        out[16..].copy_from_slice(&self.exp.to_le_bytes());
    }
    /// Inverse of [`Dyadic::to_canonical_bytes`]; mantissa must be normalized.
    pub fn from_canonical_bytes(b: &[u8; CANONICAL_BYTES]) -> Result<Dyadic, Error> {
        let mant = i128::from_le_bytes(b[..16].try_into().unwrap());
        let exp = i32::from_le_bytes(b[16..].try_into().unwrap());
        let d = Dyadic::new(mant, exp)?;
        if mant != 0 && (d.mant != mant || d.exp != exp) {
            return Err(Error::InvalidCode);
        }
        Ok(d)
    }
}

/// `mant · 2^exp` in a human-readable canonical form.
impl core::fmt::Display for Dyadic {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.mant == 0 {
            return f.write_str("0");
        }
        if self.exp == 0 {
            return write!(f, "{}", self.mant);
        }
        write!(f, "{}*2^{}", self.mant, self.exp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization() {
        let d = Dyadic::new(12, -2).unwrap(); // 12/4 = 3
        assert_eq!((d.mantissa(), d.exponent()), (3, 0));
        assert_eq!(Dyadic::new(0, 7).unwrap(), Dyadic::ZERO);
        assert_eq!(Dyadic::ZERO.exponent(), 0);
    }

    #[test]
    fn arithmetic_exact() {
        let a = Dyadic::new(1, -3).unwrap(); // 0.125
        let b = Dyadic::new(1, -2).unwrap(); // 0.25
        assert_eq!(a.add(&b).unwrap(), Dyadic::new(3, -3).unwrap()); // 0.375
        assert_eq!(a.mul(&b).unwrap(), Dyadic::new(1, -5).unwrap());
        assert_eq!(b.sub(&a).unwrap(), a);
        // 0.1 not representable — but 1/10 + 1/5 exactness shows via halves:
        let x = Dyadic::new(1, 0).unwrap();
        let y = Dyadic::new(-1, 0).unwrap();
        assert_eq!(x.add(&y).unwrap(), Dyadic::ZERO);
    }

    #[test]
    fn associativity_holds_exactly() {
        // The whole point of exact arithmetic: (a+b)+c == a+(b+c) bitwise.
        // (spans wider than 127 bits are refused with Overflow, not rounded)
        let a = Dyadic::new(1, -40).unwrap();
        let b = Dyadic::new(1, 0).unwrap();
        let c = Dyadic::new(3, -3).unwrap();
        assert_eq!(
            a.add(&b).unwrap().add(&c).unwrap(),
            b.add(&c).unwrap().add(&a).unwrap()
        );
        assert_eq!(
            a.add(&b).unwrap().add(&c).unwrap(),
            a.add(&b.add(&c).unwrap()).unwrap()
        );
    }

    #[test]
    fn total_order() {
        let v = [
            Dyadic::new(-1, 10).unwrap(),
            Dyadic::new(-7, -2).unwrap(),
            Dyadic::ZERO,
            Dyadic::new(1, -149).unwrap(),
            Dyadic::new(3, -3).unwrap(),
            Dyadic::new(1, 0).unwrap(),
            Dyadic::new(1025, 1).unwrap(),
        ];
        for w in v.windows(2) {
            assert!(w[0] < w[1], "{} !< {}", w[0], w[1]);
        }
        // same H = bitlen+exp alignment: 5*2^0 vs 3*2^1 (H=3 vs H=3) -> <
        assert!(Dyadic::new(5, 0).unwrap() < Dyadic::new(3, 1).unwrap());
        assert!(Dyadic::new(5, 0).unwrap() < Dyadic::new(1, 3).unwrap());
    }

    #[test]
    fn div_by_non_power_of_two_is_absent() {
        // div_pow2 only shifts exponents; e.g. 3 / 2^1 = 1.5 exactly
        let three = Dyadic::new(3, 0).unwrap();
        assert_eq!(three.div_pow2(1).unwrap(), Dyadic::new(3, -1).unwrap());
    }

    #[test]
    fn overflow_is_loud() {
        let big = Dyadic::new(i128::MAX, 0).unwrap(); // 127-bit odd
        let tiny = Dyadic::new(1, -1000).unwrap();
        assert_eq!(big.add(&tiny), Err(Error::Overflow));
    }

    #[test]
    fn canonical_bytes_roundtrip() {
        let d = Dyadic::new(-12345, -67).unwrap();
        let mut b = [0u8; CANONICAL_BYTES];
        d.to_canonical_bytes(&mut b);
        assert_eq!(Dyadic::from_canonical_bytes(&b).unwrap(), d);
        assert!(Dyadic::from_canonical_bytes(&[4u8; CANONICAL_BYTES]).is_err());
    }
}

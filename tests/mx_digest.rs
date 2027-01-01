//! Planted wrong-scale digest kill.
//!
//! Seed `0xD1AD1C0E2A020003`, 64 MXFP4 GEMMs, M=1 N=1 K=32. One scale
//! byte is flipped to a different finite UE8M0 code. The f16 digest must
//! change. The denominator is printed.

use dyadic_exact::gemm::{digest_f16, MxGemm};
use dyadic_exact::mx::MxFormat;
use dyadic_exact::Dyadic;

const SEED: u64 = 0xD1AD_1C0E_2A02_0003;
const CASES: usize = 64;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 32) as u8
    }
}

fn finite_scale(rng: &mut Rng) -> u8 {
    // UE8M0 124..=126 is 2^-3..=2^-1. With MXFP4 K=32 the exact dot and the
    // one-step scale flip both stay inside finite f16, so the digest can
    // observe the flip. The first candidate band 120..=134 overflowed f16
    // on case 11 (both outputs 0x7C00) even though the exact dots differed.
    124 + (rng.next_u8() % 3)
}

#[test]
fn planted_wrong_scale_changes_digest() {
    let mut rng = Rng::new(SEED);
    let mut changed = 0usize;
    for case in 0..CASES {
        let mut a_packed = [0u8; 16];
        let mut b_packed = [0u8; 16];
        for b in a_packed.iter_mut() {
            *b = rng.next_u8() & 0x77; // keep nibbles away from all-sign noise; any finite code is fine
        }
        for b in b_packed.iter_mut() {
            *b = rng.next_u8();
        }
        // Force a nonzero contribution so a scale flip can move the sum.
        a_packed[0] = 0x22;
        b_packed[0] = 0x22;
        let a_scale = [finite_scale(&mut rng)];
        let b_scale = [finite_scale(&mut rng)];
        let g = MxGemm {
            fmt: MxFormat::Fp4,
            a_packed: &a_packed,
            a_scale: &a_scale,
            b_packed: &b_packed,
            b_scale: &b_scale,
            m: 1,
            n: 1,
            k: 32,
        };
        let mut a_dec = [Dyadic::ZERO; 32];
        let mut scratch = [Dyadic::ZERO; 32];
        let mut out = [0u16; 1];
        g.recompute_f16(&mut a_dec, &mut scratch, &mut out)
            .unwrap_or_else(|e| panic!("case {case}: {e}"));
        let base = digest_f16(&out);

        let mut flipped = a_scale[0].wrapping_add(1);
        if flipped == 0xff {
            flipped = 0;
        }
        if flipped == a_scale[0] {
            flipped = a_scale[0] ^ 1;
        }
        let bad_scale = [flipped];
        let g2 = MxGemm {
            fmt: MxFormat::Fp4,
            a_packed: &a_packed,
            a_scale: &bad_scale,
            b_packed: &b_packed,
            b_scale: &b_scale,
            m: 1,
            n: 1,
            k: 32,
        };
        let mut out2 = [0u16; 1];
        g2.recompute_f16(&mut a_dec, &mut scratch, &mut out2)
            .unwrap_or_else(|e| panic!("case {case} flipped: {e}"));
        let after = digest_f16(&out2);
        assert_ne!(base, after, "case {case} digest unchanged after scale flip");
        changed += 1;
    }
    println!("wrong-scale digest changed: {changed}/{CASES}");
    assert_eq!(changed, CASES);
}

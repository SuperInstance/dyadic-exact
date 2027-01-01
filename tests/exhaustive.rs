//! Exhaustive conversion coverage: ALL 65536 f16, ALL 65536 bf16,
//! ALL 256 e4m3, ALL 256 e5m2, ALL 16 e2m1 codes, ALL 64 e2m3 + 64 e3m2,
//! and the e2m1 x e4m3 cross product (16 x 256 = 4096 scale combos, the
//! NVFP4 tensor's reachable element values).

use dyadic_exact::{downcast, format, Dyadic};

#[test]
fn all_65536_f16_bit_exact() {
    let mut n_exact = 0;
    for b in 0u32..0x10000 {
        let bits = b as u16;
        match format::from_f16(bits) {
            Err(e) => {
                assert_eq!(e, dyadic_exact::Error::NonFinite);
                assert!(bits & 0x7c00 == 0x7c00);
                continue;
            }
            Ok(d) => {
                let r = downcast::to_f16(&d);
                assert!(!r.inexact);
                let back = r.value;
                assert!(back == bits || (bits == 0x8000 && back == 0x0000));
                // f64 must hold every f16 exactly, matching Rust's own
                // f32-widening chain as an independent path
                let r64 = downcast::to_f64_bits(&d);
                assert!(!r64.inexact);
                let r32 = downcast::to_f32_bits(&d);
                assert!(!r32.inexact);
                assert_eq!(r64.value, (f32::from_bits(r32.value) as f64).to_bits());
                n_exact += 1;
            }
        }
    }
    assert_eq!(n_exact, 65536 - 2048); // exp-field-31 inf/nan codes both signs are rejected
}

#[test]
fn all_65536_bf16_bit_exact() {
    let mut ok = 0;
    for b in 0u32..0x10000 {
        let bits = b as u16;
        match format::from_bf16(bits) {
            Err(_) => {
                assert!(bits & 0x7f80 == 0x7f80);
                continue;
            }
            Ok(d) => {
                let r = downcast::to_bf16(&d);
                assert!(!r.inexact);
                assert!(r.value == bits || (bits == 0x8000 && r.value == 0));
                ok += 1;
            }
        }
    }
    assert_eq!(ok, 65536 - 256);
}

#[test]
fn all_256_e4m3_and_e5m2() {
    let mut f4 = 0;
    let mut f5 = 0;
    for byte in 0u32..256 {
        let b = byte as u8;
        if let Ok(d) = format::from_e4m3(b) {
            f4 += 1;
            let enc = downcast::exact_e4m3(&d).unwrap();
            assert!(
                enc == b || (b == 0x80 && enc == 0x00),
                "e4m3 {:02X}->{:02X}",
                b,
                enc
            );
            let r = downcast::to_f16(&d);
            // all e4m3 values except 448-class > 65504? none: max 448 -> exact f16
            assert!(!r.inexact, "e4m3 byte {:02X} must be exact in f16", b);
        } else {
            assert_eq!(b & 0x7f, 0x7f);
        }
        if let Ok(d) = format::from_e5m2(b) {
            f5 += 1;
            let enc = downcast::exact_e5m2(&d).unwrap();
            assert!(
                enc == b || (b == 0x80 && enc == 0x00),
                "e5m2 {:02X}->{:02X}",
                b,
                enc
            );
        } else {
            assert!(b & 0x7f >= 0x7c);
        }
    }
    assert_eq!(f4, 254); // 256 - NaN bytes 0x7F/0xFF
    assert_eq!(f5, 248); // 256 - inf/NaN band 0x7C..0x7F, 0xFC..0xFF
}

#[test]
fn all_16_e2m1_codes() {
    // nvfp4-codec e2m1::GRID parity: values 0, .5, 1, 1.5, 2, 3, 4, 6 (+signs)
    let grid: [(i128, i32); 8] = [
        (0, 0),
        (1, -1),
        (1, 0),
        (3, -1),
        (1, 1),
        (3, 0),
        (1, 2),
        (3, 1),
    ];
    for c in 0u8..16 {
        let d = format::from_e2m1(c);
        let (m, e) = grid[(c & 7) as usize];
        let want = Dyadic::new(m, e).unwrap();
        let want = if c & 8 != 0 { want.neg() } else { want };
        if want.is_zero() {
            assert!(d.is_zero()); // -0 folds (harness parity)
        } else {
            assert_eq!(d, want, "code {:X}", c);
        }
        assert_eq!(downcast::to_f16(&d).value, {
            // independent recomputation via the value table
            let v = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
            let v = if c & 8 != 0 { -v } else { v };
            let fb = v.to_bits();
            let d2 = format::from_f32_bits(fb).unwrap();
            downcast::to_f16(&d2).value
        });
    }
}

#[test]
fn all_fp6_codes_embed_exactly_into_e4m3() {
    // Mirrors fleet experiment #10 (groundbreaking-experiments.md §10):
    // 64/64 E2M3 and 64/64 E3M2 round-trip bit-exactly through FP8-E4M3.
    let mut c1 = 0;
    let mut c2 = 0;
    for code in 0u8..64 {
        let d = format::from_e2m3(code);
        let emb = downcast::exact_e4m3(&d).expect("E2M3 embeds exactly");
        assert!(
            emb == format::E2M3_TO_E4M3[code as usize]
                || (d.is_zero() && format::E2M3_TO_E4M3[code as usize] == 0x80),
            "e2m3 {:02X} -> {:02X}",
            code,
            emb
        );
        let back = format::from_e4m3(emb).unwrap();
        if d.is_zero() {
            assert!(back.is_zero());
        } else {
            assert_eq!(back, d);
        }
        c1 += 1;
        let d = format::from_e3m2(code);
        let emb = downcast::exact_e4m3(&d).expect("E3M2 embeds exactly");
        assert!(
            emb == format::E3M2_TO_E4M3[code as usize]
                || (d.is_zero() && format::E3M2_TO_E4M3[code as usize] == 0x80),
            "e3m2 {:02X} -> {:02X}",
            code,
            emb
        );
        let back = format::from_e4m3(emb).unwrap();
        if d.is_zero() {
            assert!(back.is_zero());
        } else {
            assert_eq!(back, d);
        }
        c2 += 1;
    }
    assert_eq!((c1, c2), (64, 64));
}

#[test]
fn e2m1_x_e4m3_cross_product_exact() {
    // Every NVFP4 element value (16 codes x 256 e4m3 scale bytes) is a
    // dyadic whose f64 downcast is exact AND equals the IEEE f64 product of
    // the decoded floats — cross-checking the whole chain against hardware
    // rounding where the product provably fits 53 bits.
    let mut combos = 0;
    for code in 0u8..16 {
        let e = format::from_e2m1(code);
        for sbyte in 0u32..256 {
            let s = match format::from_e4m3(sbyte as u8) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let p = e.mul(&s).unwrap();
            let r64 = downcast::to_f64_bits(&p);
            assert!(!r64.inexact, "e2m1 {} x e4m3 {:02X}", code, sbyte);
            combos += 1;
            // signed-zero folding: both sides are +/-0, magnitude is the claim
            if p.is_zero() {
                assert_eq!(r64.value & 0x7fff_ffff_ffff_ffff, 0);
                continue;
            }
            // independent f32-side product (f32 hardware semantics), widened:
            let a32 = downcast::to_f32(&e).value;
            let b32 = downcast::to_f32(&s).value;
            assert_eq!(r64.value, ((a32 as f64) * (b32 as f64)).to_bits());
        }
    }
    assert_eq!(combos, 16 * 254);
}

#[test]
fn order_and_arithmetic_properties() {
    // deterministic LCG (no rand dependency)
    let mut state: u64 = 0x2545F4914F6CDD1D;
    let mut nxt = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let mut vs = Vec::new();
    for _ in 0..300 {
        let mant = (nxt() as i128) - 0x8000_0000;
        let exp = (nxt() % 60) as i32 - 40;
        if let Ok(d) = Dyadic::new(mant, exp) {
            vs.push(d);
        }
    }
    for i in 0..vs.len() {
        let a = vs[i];
        let b = vs[(i * 7 + 3) % vs.len()];
        let c = vs[(i * 13 + 11) % vs.len()];
        assert_eq!(a.add(&b).unwrap(), b.add(&a).unwrap());
        assert_eq!(
            a.add(&b).unwrap().add(&c).unwrap(),
            a.add(&b.add(&c).unwrap()).unwrap(),
            "associativity broken"
        );
        assert_eq!(
            a.mul(&b).unwrap().mul(&c).unwrap(),
            a.mul(&b.mul(&c).unwrap()).unwrap()
        );
        assert_eq!(a.mul(&b).unwrap(), b.mul(&a).unwrap());
        // distributivity: a*(b+c) == a*b + a*c (when it fits)
        if let (Ok(bp), Ok(_)) = (b.add(&c), a.mul(&b)) {
            if let (Ok(l), Ok(r1), Ok(r2)) = (a.mul(&bp), a.mul(&b), a.mul(&c)) {
                if let Ok(r) = r1.add(&r2) {
                    assert_eq!(l, r);
                }
            }
        }
        // order consistency: cmp matches add-sub roundtrip
        let s = a.add(&b).unwrap().sub(&b).unwrap();
        assert_eq!(s, a);
        match a.cmp(&b) {
            core::cmp::Ordering::Less => assert!(a.sub(&b).unwrap().sign() < 0),
            core::cmp::Ordering::Greater => assert!(a.sub(&b).unwrap().sign() > 0),
            core::cmp::Ordering::Equal => assert_eq!(a, b),
        }
    }
}

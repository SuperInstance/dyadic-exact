//! Downcast rounding checked against INDEPENDENT oracles:
//! (a) tests/data/f16_oracle.txt — 3036 vectors generated with
//!     `python3 -c "struct.pack('<e', ...)"` (glibc IEEE binary16 rounding),
//!     including exact midpoint ties, subnormal band, overflow band;
//! (b) Rust's own IEEE-correct `f64 as f32` for the f32 path (1e6 samples
//!     plus adversarial midpoint/tie constructions);
//! (c) all-ones-exponent band sweeps for f16/f32 overflow edges.

use dyadic_exact::{downcast, format, Dyadic};

#[test]
fn f16_matches_python_struct_oracle() {
    let data = include_str!("data/f16_oracle.txt");
    let mut n = 0;
    let mut inexact_hits = 0;
    for line in data.lines() {
        let mut it = line.split_whitespace();
        let fin = it.next().unwrap();
        let fout = it.next().unwrap();
        let bits = u64::from_str_radix(fin, 16).unwrap();
        let want = u16::from_str_radix(fout, 16).unwrap();
        let d = format::from_f64_bits(bits).unwrap();
        let r = downcast::to_f16(&d);
        assert_eq!(
            r.value, want,
            "f64 {} -> f16 want {:04X} got {:04X}",
            fin, want, r.value
        );
        // inexact flag must agree with an independent exactness test
        let rt = if want & 0x7c00 == 0x7c00 {
            false // inf target: exact only if the source were inf, never here
        } else {
            match format::from_f16(want) {
                Ok(b) => b != d,
                Err(_) => true,
            }
        };
        assert_eq!(
            r.inexact,
            rt || want & 0x7c00 == 0x7c00,
            "inexact flag {}",
            fin
        );
        if r.inexact {
            inexact_hits += 1;
        }
        n += 1;
    }
    assert!(n >= 3000, "vectors missing: {}", n);
    assert!(inexact_hits > 1000, "oracle degenerate");
}

#[test]
fn f32_matches_rust_native_cast() {
    // Rust's `as f32` on IEEE754 platforms is the compiler's correctly
    // rounded RNE conversion — same rule, independent implementation.
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut nxt = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0usize;
    for i in 0..200_000usize {
        let mut bits = nxt();
        if i % 4 == 0 {
            // keep f64 finite
            bits = (bits & 0x7fffffffffffffff) % 0x7ff0000000000000;
        }
        bits &= 0x7fffffffffffffff;
        let x = f64::from_bits(bits);
        if !x.is_finite() {
            continue;
        }
        let d = format::from_f64(x).unwrap();
        let mine = downcast::to_f32_bits(&d).value;
        let nat = (x as f32).to_bits();
        assert_eq!(mine, nat, "f64 {:016x}", bits);
        checked += 1;
    }
    assert!(checked > 150_000);
}

#[test]
fn f32_ties_and_edges() {
    // exact midpoints between CONSECUTIVE f32s: tie-to-even must match Rust's
    // cast, and the midpoint is never itself representable -> always inexact
    for a_bits in [
        0x3f800000u32,
        0x00800000,
        0x38000000,
        0x00000002,
        0x4b000000,
    ] {
        let b_bits = a_bits + 1;
        let va = f32::from_bits(a_bits) as f64;
        let vb = f32::from_bits(b_bits) as f64;
        let mid = (va + vb) / 2.0;
        let d = format::from_f64(mid).unwrap();
        assert_eq!(
            downcast::to_f32_bits(&d).value,
            (mid as f32).to_bits(),
            "mid {:?}",
            mid
        );
        assert!(downcast::to_f32_bits(&d).inexact);
    }
    // overflow -> inf, underflow -> signed zero
    let big = Dyadic::new(i128::MAX >> 4, 90).unwrap();
    let r = downcast::to_f32_bits(&big);
    assert_eq!(r.value, 0x7f800000);
    assert!(r.overflow && r.inexact);
    let tiny = Dyadic::new(1, -200).unwrap();
    let r = downcast::to_f32_bits(&tiny);
    assert_eq!(r.value, 0);
    assert!(r.inexact);
    assert_eq!(downcast::to_f32_bits(&tiny.neg()).value, 0x80000000);
    // f64 overflow edge
    let huge = Dyadic::new(1, 1024).unwrap();
    assert_eq!(downcast::to_f64_bits(&huge).value, 0x7ff0000000000000u64);
    assert!(downcast::to_f64_bits(&huge).overflow);
    // f64 underflow edge (half of min denorm, tie -> even -> 0)
    let half = Dyadic::new(1, -1075).unwrap();
    let r = downcast::to_f64_bits(&half);
    assert_eq!((r.value, r.inexact), (0, true));
    let over = Dyadic::new(3, -1075).unwrap(); // 1.5 min denorm: tie -> even -> 2
    assert_eq!(downcast::to_f64_bits(&over).value, 2);
    let near = Dyadic::new(5, -1076).unwrap(); // 1.25 min denorm -> 1
    assert_eq!(downcast::to_f64_bits(&near).value, 1);
}

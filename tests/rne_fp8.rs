//! RNE FP8 encoders: every finite code round-trips, and overflow follows
//! the named SAT / NONSAT rules. Denominators are printed.

use dyadic_exact::downcast::{exact_e4m3, exact_e5m2, to_e4m3, to_e5m2};
use dyadic_exact::format::{from_e4m3, from_e5m2};
use dyadic_exact::Dyadic;

#[test]
fn rne_e4m3_roundtrip_finite_codes() {
    let mut matched = 0usize;
    let mut total = 0usize;
    for byte in 0u16..256 {
        let b = byte as u8;
        if let Ok(d) = from_e4m3(b) {
            let r = to_e4m3(&d);
            let ok = r.value == b || (b == 0x80 && r.value == 0x00);
            assert!(ok, "e4m3 {b:02X} -> {:02X}", r.value);
            assert!(!r.inexact);
            assert!(!r.overflow);
            // exact-only encoder still agrees on-grid
            let exact = exact_e4m3(&d).unwrap();
            assert!(exact == b || (b == 0x80 && exact == 0x00));
            matched += 1;
            total += 1;
        }
    }
    println!("RNE E4M3 roundtrip: {matched}/{total}");
    assert_eq!((matched, total), (254, 254));
}

#[test]
fn rne_e5m2_roundtrip_finite_codes() {
    let mut matched = 0usize;
    let mut total = 0usize;
    for byte in 0u16..256 {
        let b = byte as u8;
        if let Ok(d) = from_e5m2(b) {
            let r = to_e5m2(&d);
            let ok = r.value == b || (b == 0x80 && r.value == 0x00);
            assert!(ok, "e5m2 {b:02X} -> {:02X}", r.value);
            assert!(!r.inexact);
            assert!(!r.overflow);
            let exact = exact_e5m2(&d).unwrap();
            assert!(exact == b || (b == 0x80 && exact == 0x00));
            matched += 1;
            total += 1;
        }
    }
    println!("RNE E5M2 roundtrip: {matched}/{total}");
    assert_eq!((matched, total), (248, 248));
}

#[test]
fn rne_e4m3_overflow_saturates() {
    let big = Dyadic::new(1, 10).unwrap(); // 1024 > 448
    let r = to_e4m3(&big);
    assert_eq!(r.value, 0x7e);
    assert!(r.overflow && r.inexact);
    let r = to_e4m3(&big.neg());
    assert_eq!(r.value, 0xfe);
    assert!(r.overflow);
}

#[test]
fn rne_e5m2_overflow_to_inf() {
    let big = Dyadic::new(1, 16).unwrap(); // 65536 > 57344
    let r = to_e5m2(&big);
    assert_eq!(r.value, 0x7c);
    assert!(r.overflow && r.inexact);
    let r = to_e5m2(&big.neg());
    assert_eq!(r.value, 0xfc);
}

#[test]
fn exact_only_still_refuses_off_grid() {
    let half = Dyadic::new(1, -1).unwrap(); // 0.5 is on E4M3? 0.5 = 2^-1, E4M3 min normal 2^-6, yes 0.5 is on grid
    assert!(exact_e4m3(&half).is_some());
    let off = Dyadic::new(1, -10).unwrap(); // 2^-10 below E4M3 min subnormal 2^-9
    assert!(exact_e4m3(&off).is_none());
    let r = to_e4m3(&off);
    assert!(r.inexact);
}

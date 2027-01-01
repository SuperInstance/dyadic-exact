//! Host bench for the exact paths. Uses `std::time` only.
//! Every rate prints its denominator.

use dyadic_exact::gemm::{exact_dot, MxGemm};
use dyadic_exact::mx::{decode_scaled, MxFormat};
use dyadic_exact::Dyadic;
use std::time::Instant;

fn main() {
    // MXFP4 full finite domain: 255 scales x 16 codes.
    let mut checked = 0usize;
    let total = 255usize * 16;
    let t0 = Instant::now();
    for scale in 0u8..=0xfe {
        for code in 0u8..16 {
            let _ = decode_scaled(MxFormat::Fp4, code, scale).unwrap();
            checked += 1;
        }
    }
    let dt = t0.elapsed();
    println!("mxfp4 decode: {checked}/{total} in {} ns", dt.as_nanos());

    // Exact dot of 32 unit values, repeated.
    let v = [Dyadic::ONE; 32];
    let reps = 10_000usize;
    let mut ok = 0usize;
    let t1 = Instant::now();
    for _ in 0..reps {
        let s = exact_dot(&v, &v).unwrap();
        assert_eq!(s, Dyadic::new(32, 0).unwrap());
        ok += 1;
    }
    let dt = t1.elapsed();
    println!("exact_dot32: {ok}/{reps} in {} ns", dt.as_nanos());

    // MXFP4 GEMM recompute, M=2 N=2 K=32.
    let a_packed = [0x22u8; 32];
    let b_packed = [0x22u8; 32];
    let a_scale = [127u8; 2];
    let b_scale = [127u8; 2];
    let g = MxGemm {
        fmt: MxFormat::Fp4,
        a_packed: &a_packed,
        a_scale: &a_scale,
        b_packed: &b_packed,
        b_scale: &b_scale,
        m: 2,
        n: 2,
        k: 32,
    };
    let gemm_reps = 1_000usize;
    let mut gemm_ok = 0usize;
    let mut a_dec = [Dyadic::ZERO; 64];
    let mut scratch = [Dyadic::ZERO; 32];
    let mut out = [0u16; 4];
    let t2 = Instant::now();
    for _ in 0..gemm_reps {
        g.recompute_f16(&mut a_dec, &mut scratch, &mut out).unwrap();
        gemm_ok += 1;
    }
    let dt = t2.elapsed();
    println!(
        "mxfp4 gemm 2x2x32: {gemm_ok}/{gemm_reps} in {} ns",
        dt.as_nanos()
    );
}

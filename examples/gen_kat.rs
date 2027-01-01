//! Generate the redistributable KAT fixture from the exact core.
//!
//! Writes `tests/data/kat/` and prints the pinned digests. This is not
//! the fleet dump. Provenance is recorded in PROVENANCE.md.

use dyadic_exact::gemm::{digest_f16, MxGemm, Nvfp4Gemm};
use dyadic_exact::mx::{self, MxFormat};
use dyadic_exact::sha256;
use dyadic_exact::Dyadic;
use std::fs;
use std::path::PathBuf;

fn hex32(d: &[u8; 32]) -> String {
    let mut hex = [0u8; 64];
    sha256::to_hex(d, &mut hex);
    String::from_utf8(hex.to_vec()).unwrap()
}

fn main() {
    let dir = PathBuf::from("tests/data/kat");
    fs::create_dir_all(&dir).unwrap();

    // NVFP4 fixture: M=2, N=2, K=16. Codes and E4M3-grid scales chosen
    // here, then recomputed by the exact core.
    let m = 2usize;
    let n = 2usize;
    let k = 16usize;
    let mut a_packed = vec![0u8; m * k / 2];
    let mut b_packed = vec![0u8; n * k / 2];
    for (i, b) in a_packed.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(3).wrapping_add(0x21)) & 0x77;
    }
    for (i, b) in b_packed.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(5).wrapping_add(0x12)) & 0x77;
    }
    let a_scale = vec![1.0f32.to_bits(); m * k / 16];
    let b_scale = vec![2.0f32.to_bits(); n * k / 16];
    let alpha_bits = 1.0f32.to_bits();
    let g = Nvfp4Gemm {
        a_packed: &a_packed,
        a_scale: &a_scale,
        b_packed: &b_packed,
        b_scale: &b_scale,
        alpha_bits,
        m,
        n,
        k,
    };
    let mut a_dec = vec![Dyadic::ZERO; m * k];
    let mut scratch = vec![Dyadic::ZERO; k];
    let mut out = vec![0u16; m * n];
    g.recompute_f16(&mut a_dec, &mut scratch, &mut out).unwrap();
    let nv_digest = digest_f16(&out);
    fs::write(dir.join("nvfp4_a_packed.bin"), &a_packed).unwrap();
    fs::write(dir.join("nvfp4_b_packed.bin"), &b_packed).unwrap();
    let mut asb = Vec::new();
    for s in &a_scale {
        asb.extend_from_slice(&s.to_le_bytes());
    }
    let mut bsb = Vec::new();
    for s in &b_scale {
        bsb.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(dir.join("nvfp4_a_scale.f32"), &asb).unwrap();
    fs::write(dir.join("nvfp4_b_scale.f32"), &bsb).unwrap();
    let mut outb = Vec::new();
    for v in &out {
        outb.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(dir.join("nvfp4_d_f16.bin"), &outb).unwrap();
    fs::write(
        dir.join("nvfp4_meta.txt"),
        format!("{m} {n} {k} 1.0 {alpha_bits:08x}\n"),
    )
    .unwrap();

    // MXFP4 fixture: M=2, N=2, K=32, UE8M0 scale 127 (= 2^0).
    let m = 2usize;
    let n = 2usize;
    let k = 32usize;
    let row_bytes = MxFormat::Fp4.packed_row_bytes(k);
    let mut a_packed = vec![0u8; m * row_bytes];
    let mut b_packed = vec![0u8; n * row_bytes];
    for (i, b) in a_packed.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(7).wrapping_add(0x34)) & 0x77;
    }
    for (i, b) in b_packed.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(11).wrapping_add(0x15)) & 0x77;
    }
    let a_scale = vec![127u8; m * (k / mx::MX_BLOCK)];
    let b_scale = vec![128u8; n * (k / mx::MX_BLOCK)]; // 2^1
    let g = MxGemm {
        fmt: MxFormat::Fp4,
        a_packed: &a_packed,
        a_scale: &a_scale,
        b_packed: &b_packed,
        b_scale: &b_scale,
        m,
        n,
        k,
    };
    let mut a_dec = vec![Dyadic::ZERO; m * k];
    let mut scratch = vec![Dyadic::ZERO; k];
    let mut out = vec![0u16; m * n];
    g.recompute_f16(&mut a_dec, &mut scratch, &mut out).unwrap();
    let mx_digest = digest_f16(&out);
    fs::write(dir.join("mxfp4_a_packed.bin"), &a_packed).unwrap();
    fs::write(dir.join("mxfp4_b_packed.bin"), &b_packed).unwrap();
    fs::write(dir.join("mxfp4_a_scale.bin"), &a_scale).unwrap();
    fs::write(dir.join("mxfp4_b_scale.bin"), &b_scale).unwrap();
    let mut outb = Vec::new();
    for v in &out {
        outb.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(dir.join("mxfp4_d_f16.bin"), &outb).unwrap();
    fs::write(dir.join("mxfp4_meta.txt"), format!("{m} {n} {k}\n")).unwrap();

    println!("nvfp4 fixture digest: {}", hex32(&nv_digest));
    println!("mxfp4 fixture digest: {}", hex32(&mx_digest));
}

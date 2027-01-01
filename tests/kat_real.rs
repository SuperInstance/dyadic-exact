//! Known-answer test on REAL fleet data: the xhw dory2 NVFP4 GEMM dump
//! whose exact recomputation digest was bit-identical across Thor CPU and
//! the UNO Q board. If the dump directory is not on this machine (CI from a
//! fresh checkout), the test SKIPs loudly — the digest constant below is
//! re-derivable with the command recorded in PROVENANCE.md.

use dyadic_exact::gemm::{self, Nvfp4Gemm};
use dyadic_exact::sha256;
use dyadic_exact::Dyadic;

const XHW: &str = "/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/xhw/dump";

/// sha256 over the little-endian packed u16 stream, exactly the byte order of
/// exact_fp16_check.py's `struct.pack('<%dH', ...)`.
fn sha256_of_bits_le_u16(bits: &[u16]) -> [u8; 32] {
    let mut h = sha256::Sha256::new();
    for b in bits {
        h.update(&b.to_le_bytes());
    }
    let mut out = [0u8; 32];
    h.finish(&mut out);
    out
}

#[test]
fn dory2_nvfp4_gemm_recompute_digest() {
    let dir = std::path::Path::new(XHW);
    if !dir.join("meta.txt").exists() {
        eprintln!("SKIP dory2_nvfp4_gemm_recompute_digest: xhw dump not present");
        return;
    }
    let read = |name: &str| -> Vec<u8> {
        std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{}: {}", name, e))
    };
    let meta = String::from_utf8(read("meta.txt")).unwrap();
    let mp: Vec<&str> = meta.split_whitespace().collect();
    let (m, n, k): (usize, usize, usize) = (
        mp[0].parse().unwrap(),
        mp[1].parse().unwrap(),
        mp[2].parse().unwrap(),
    );
    assert_eq!((m, n, k), (8, 512, 3072));
    let alpha_bits = u32::from_str_radix(mp[4].trim_start_matches("0x"), 16).unwrap();
    assert_eq!(alpha_bits, 0x38d86186);

    let ap = read("A_packed.bin");
    let bp = read("B_packed.bin");
    assert_eq!(ap.len(), m * k / 2);
    assert_eq!(bp.len(), n * k / 2);

    // size contract incl. the documented B_scale.f32 4080-byte tail bug
    let asb = read("A_scale.f32");
    let bsb = read("B_scale.f32");
    let (a_bytes, a_tail) =
        Nvfp4Gemm::scales_from_le_bytes("A_scale.f32", &asb, m * k / 16).unwrap();
    let (b_bytes, b_tail) =
        Nvfp4Gemm::scales_from_le_bytes("B_scale.f32", &bsb, n * k / 16).unwrap();
    assert_eq!(a_tail, 0);
    assert_eq!(b_tail, 4080, "B_scale tail changed — re-audit the dump");
    let le = |buf: &[u8]| -> Vec<u32> {
        buf.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let a_scale = le(a_bytes);
    let b_scale = le(b_bytes);
    // the dump's f32 scales are exactly on the e4m3 grid (this is what makes
    // exact_fp16_check.py's round(scale*512) lossless — proved here instead)
    assert!(Nvfp4Gemm::scales_on_e4m3_grid(&a_scale));
    assert!(Nvfp4Gemm::scales_on_e4m3_grid(&b_scale));

    let g = Nvfp4Gemm {
        a_packed: &ap,
        a_scale: &a_scale,
        b_packed: &bp,
        b_scale: &b_scale,
        alpha_bits,
        m,
        n,
        k,
    };
    let mut a_dec = vec![Dyadic::ZERO; m * k];
    let mut scratch = vec![Dyadic::ZERO; k];
    let mut out = vec![0u16; m * n];
    let summ = g.recompute_f16(&mut a_dec, &mut scratch, &mut out).unwrap();
    assert_eq!(summ.outputs, m * n);

    let d = sha256_of_bits_le_u16(&out);
    let mut hex = [0u8; 64];
    sha256::to_hex(&d, &mut hex);
    let got = std::str::from_utf8(&hex).unwrap().to_string();
    // cross-device certified value: Thor CPU == UNO Q, result_thor_cpu.json
    assert_eq!(
        got,
        "296de0d00a2a55dc05d673c07d312da007ce1756a2b716ff556dfd35dff222a7"
    );

    // the GPU is within 1 FP16 ULP on every one of the 4096 outputs, with
    // exactly one bit-mismatch — the fleet's headline witness result
    let db = read("D_gpu.f16");
    assert_eq!(db.len(), m * n * 2);
    let gpu: Vec<u16> = db
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut mism = Vec::new();
    let mut maxu = 0u32;
    for (i, (x, y)) in out.iter().zip(&gpu).enumerate() {
        if x != y {
            let mm = i % m;
            let nn = i / m;
            mism.push((mm, nn));
            maxu = maxu.max(gemm::ulp_dist_f16(*x, *y));
        }
    }
    assert_eq!(maxu, 1, "GPU must be within 1 ULP of exact");
    assert_eq!(mism, vec![(1, 99)], "exact_fp16_check witness parity");

    // and the exact digest reproduces the Python witness's own digest helper
    // byte-for-byte through the public library helper too
    let mut bytes = vec![0u8; out.len() * 2];
    gemm::f16_bits_to_le_bytes(&out, &mut bytes);
    assert_eq!(sha256::sha256(&bytes), d);
}

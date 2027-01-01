//! `dyadic-exact` CLI — an interactive exactness oracle.
//!
//! Subcommands: convert / dot / recompute / law. Exit codes: 0 success,
//! 1 data or verification failure (loud, fleet rule), 2 usage error.

use dyadic_exact::{downcast, format, gemm, json, Dyadic};
use std::io::Read;
use std::process::ExitCode;

const USAGE: &str = "\
dyadic-exact 0.2.0 — exact dyadic-rational arithmetic (zero float rounding)

USAGE:
  dyadic-exact convert  --from FMT --hex BITS [--json]
  dyadic-exact dot      --from FMT --a HEX,HEX,... --b HEX,HEX,... [--json]
  dyadic-exact recompute --weights DIR [--expect SHA256HEX]
  dyadic-exact law      --significand P --b B

  FMT  f16 | bf16 | f32 | f64 | e4m3 | e5m2 | e2m1 | e2m3 | e3m2
  BITS hex bit pattern/code of the format (2/4/8 digits)
  DIR  dump dir: meta.txt, A_packed.bin, A_scale.f32, B_packed.bin,
       B_scale.f32 [, D_gpu.f16]  (xhw dory2 witness layout)

Exit: 0 ok, 1 data/verify failure, 2 usage error.";

fn parse_hex(s: &str) -> Result<u64, String> {
    let s = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    if s.is_empty() || s.len() > 16 {
        return Err(format!("bad hex literal: '{}'", s));
    }
    u64::from_str_radix(s, 16).map_err(|e| format!("bad hex literal '{}': {}", s, e))
}

fn fmt_len(f: &str) -> Result<usize, String> {
    Ok(match f {
        "f16" | "bf16" => 2,
        "f32" => 4,
        "f64" => 8,
        "e4m3" | "e5m2" => 1,
        "e2m1" => 1,
        "e2m3" | "e3m2" => 1,
        _ => return Err(format!("unknown format '{}' (see usage)", f)),
    })
}

fn decode(f: &str, bits: u64) -> Result<Dyadic, String> {
    Ok(match f {
        "f16" => format::from_f16(bits as u16).map_err(|e| e.to_string())?,
        "bf16" => format::from_bf16(bits as u16).map_err(|e| e.to_string())?,
        "f32" => format::from_f32_bits(bits as u32).map_err(|e| e.to_string())?,
        "f64" => format::from_f64_bits(bits).map_err(|e| e.to_string())?,
        "e4m3" => format::from_e4m3(bits as u8).map_err(|e| e.to_string())?,
        "e5m2" => format::from_e5m2(bits as u8).map_err(|e| e.to_string())?,
        "e2m1" => format::from_e2m1(bits as u8),
        "e2m3" => format::from_e2m3(bits as u8),
        "e3m2" => format::from_e3m2(bits as u8),
        _ => return Err("internal: bad format".into()),
    })
}

/// Exact decimal expansion when the integer numerator fits u128 (the
/// identity-death §6 boundary is then visible in the digit count).
fn exact_decimal(d: &Dyadic) -> Option<String> {
    let (m, e) = (d.mantissa(), d.exponent());
    if m == 0 {
        return Some("0".into());
    }
    let neg = m < 0;
    let mu = m.unsigned_abs();
    let sign = if neg { "-" } else { "" };
    if e >= 0 {
        let v = mu.checked_shl(e as u32)?;
        return Some(format!("{}{}", sign, v));
    }
    // v = (m * 5^-e) / 10^-e : exactly -e fractional digits
    let k = (-e) as usize;
    let mut num = mu;
    for _ in 0..k {
        num = num.checked_mul(5)?;
    }
    let digits = num.to_string();
    let body = if digits.len() > k {
        let cut = digits.len() - k;
        format!("{}.{}", &digits[..cut], &digits[cut..])
    } else {
        format!("0.{}{}", "0".repeat(k - digits.len()), digits)
    };
    Some(format!("{}{}", sign, body))
}

fn get<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

fn cmd_convert(args: &[String]) -> u8 {
    let Some(f) = get(args, "--from") else {
        eprintln!("convert: --from required");
        return 2;
    };
    let Some(hexs) = get(args, "--hex") else {
        eprintln!("convert: --hex required");
        return 2;
    };
    let want = match fmt_len(f) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("{}", e);
            return 2;
        }
    };
    let bits = match parse_hex(hexs) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{}", e);
            return 2;
        }
    };
    if hexs.replace("0x", "").replace("0X", "").len() > want * 2 {
        eprintln!("convert: '{}' takes at most {} hex digits", f, want * 2);
        return 2;
    }
    let d = match decode(f, bits) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("convert: {} {} is not finite/valid: {}", f, hexs, e);
            return 1;
        }
    };
    let f64r = downcast::to_f64_bits(&d);
    let f32r = downcast::to_f32_bits(&d);
    let f16r = downcast::to_f16(&d);
    let e4 = downcast::exact_e4m3(&d);
    let dec = exact_decimal(&d);
    if args.iter().any(|a| a == "--json") {
        println!(
            "{{\"schema\":\"{}\",\"op\":\"convert\",\"format\":\"{}\",\"bits\":\"{}\",\"mant\":{},\"exp\":{},\"exact_decimal\":{},\"f64\":\"{:016x}\",\"f64_inexact\":{},\"f32\":\"{:08x}\",\"f32_inexact\":{},\"f16\":\"{:04x}\",\"f16_inexact\":{},\"e4m3_exact\":{}}}",
            json::SCHEMA, f, hexs.to_lowercase(), d.mantissa(), d.exponent(),
            match &dec { Some(s) => format!("\"{}\"", s), None => "null".into() },
            f64r.value, f64r.inexact, f32r.value, f32r.inexact, f16r.value, f16r.inexact,
            match e4 { Some(c) => format!("\"{:02x}\"", c), None => "null".into() }
        );
    } else {
        println!("input        {} = {}", hexs, d);
        println!(
            "canonical    mant={} exp={} (value = mant*2^exp)",
            d.mantissa(),
            d.exponent()
        );
        println!("exact decimal {}", dec.unwrap_or_else(|| format!(
            "needs >128-bit expansion; exact length would be {} fractional digits (identity-death, report §6)",
            (-d.exponent()).max(0)
        )));
        println!(
            "f64          {:016x}{}",
            f64r.value,
            if f64r.inexact {
                "  [INEXACT RNE]"
            } else {
                "  [exact]"
            }
        );
        println!(
            "f32          {:08x}{}",
            f32r.value,
            if f32r.inexact {
                "  [INEXACT RNE]"
            } else {
                "  [exact]"
            }
        );
        println!(
            "f16          {:04x}{}",
            f16r.value,
            if f16r.inexact {
                "  [INEXACT RNE]"
            } else {
                "  [exact]"
            }
        );
        println!(
            "e4m3 exact   {}",
            e4.map(|c| format!("{:02x}", c))
                .unwrap_or_else(|| "not representable (refused)".into())
        );
    }
    0
}

fn parse_list(s: &str, f: &str) -> Result<Vec<Dyadic>, String> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        let bits = parse_hex(tok)?;
        out.push(decode(f, bits)?);
    }
    if out.is_empty() {
        return Err("empty operand list".into());
    }
    Ok(out)
}

fn cmd_dot(args: &[String]) -> u8 {
    let Some(f) = get(args, "--from") else {
        eprintln!("dot: --from required");
        return 2;
    };
    if let Err(e) = fmt_len(f) {
        eprintln!("{}", e);
        return 2;
    }
    let Some(av) = get(args, "--a") else {
        eprintln!("dot: --a required (comma-separated hex codes)");
        return 2;
    };
    let Some(bs) = get(args, "--b") else {
        eprintln!("dot: --b required");
        return 2;
    };
    let (a, b) = match (parse_list(av, f), parse_list(bs, f)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("dot: {}", e);
            return 1;
        }
    };
    let r = match gemm::exact_dot(&a, &b) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("dot: {}", e);
            return 1;
        }
    };
    let f64r = downcast::to_f64_bits(&r);
    let f16r = downcast::to_f16(&r);
    if args.iter().any(|x| x == "--json") {
        let abits: Vec<u64> = a.iter().map(|d| d.mantissa() as u64).collect();
        let bbits: Vec<u64> = b.iter().map(|d| d.mantissa() as u64).collect();
        println!(
            "{}",
            json::dot_report(
                f,
                &abits,
                &bbits,
                &r,
                f64r.value,
                f64r.inexact,
                f16r.value,
                f16r.inexact
            )
        );
    } else {
        println!("dot({} x {}) = {}", a.len(), b.len(), r);
        println!(
            "  f64 {:016x}{}",
            f64r.value,
            if f64r.inexact { "  [INEXACT]" } else { "" }
        );
        println!(
            "  f16 {:04x}{}",
            f16r.value,
            if f16r.inexact { " [INEXACT]" } else { "" }
        );
    }
    0
}

fn read_file(p: &std::path::Path) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    std::fs::File::open(p)
        .map_err(|e| format!("{}: {}", p.display(), e))?
        .read_to_end(&mut buf)
        .map_err(|e| format!("{}: read: {}", p.display(), e))?;
    Ok(buf)
}

fn hex32(d: &[u8; 32], out: &mut [u8; 64]) {
    dyadic_exact::sha256::to_hex(d, out);
}

fn cmd_recompute(args: &[String]) -> u8 {
    let Some(dir) = get(args, "--weights") else {
        eprintln!("recompute: --weights DIR required");
        return 2;
    };
    let dir = std::path::PathBuf::from(dir);
    let meta = match read_file(&dir.join("meta.txt")) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("recompute: {}", e);
            return 1;
        }
    };
    let mp: Vec<String> = String::from_utf8_lossy(&meta)
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();
    if mp.len() < 5 {
        eprintln!("recompute: meta.txt must be 'M N K gscale gscale_bits'");
        return 1;
    }
    let (m, n, k): (usize, usize, usize) = match (mp[0].parse(), mp[1].parse(), mp[2].parse()) {
        (Ok(m), Ok(n), Ok(k)) => (m, n, k),
        _ => {
            eprintln!("recompute: bad meta dims");
            return 1;
        }
    };
    let alpha_bits = match u32::from_str_radix(mp[4].trim_start_matches("0x"), 16) {
        Ok(b) => b,
        Err(_) => {
            eprintln!("recompute: bad gscale bits '{}'", mp[4]);
            return 1;
        }
    };
    let (ap, bp) = match (
        read_file(&dir.join("A_packed.bin")),
        read_file(&dir.join("B_packed.bin")),
    ) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("recompute: {}", e);
            return 1;
        }
    };
    let (asb, bsb) = match (
        read_file(&dir.join("A_scale.f32")),
        read_file(&dir.join("B_scale.f32")),
    ) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("recompute: {}", e);
            return 1;
        }
    };
    let a_bytes = match gemm::Nvfp4Gemm::scales_from_le_bytes("A_scale.f32", &asb, m * k / 16) {
        Ok((b, _)) => b,
        Err(e) => {
            eprintln!("recompute: {}", e);
            return 1;
        }
    };
    let (b_bytes, tail) =
        match gemm::Nvfp4Gemm::scales_from_le_bytes("B_scale.f32", &bsb, n * k / 16) {
            Ok((b, t)) => (b, t),
            Err(e) => {
                eprintln!("recompute: {}", e);
                return 1;
            }
        };
    if tail > 0 {
        eprintln!(
            "recompute: B_scale.f32 has {} trailing bytes (known dump bug) — skipped",
            tail
        );
    }
    let le_to_u32 = |buf: &[u8]| -> Vec<u32> {
        buf.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let a_scale = le_to_u32(a_bytes);
    let b_scale = le_to_u32(b_bytes);
    let grid_ok = gemm::Nvfp4Gemm::scales_on_e4m3_grid(&a_scale)
        && gemm::Nvfp4Gemm::scales_on_e4m3_grid(&b_scale);
    let g = gemm::Nvfp4Gemm {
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
    let summ = match g.recompute_f16(&mut a_dec, &mut scratch, &mut out) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("recompute: {}", e);
            return 1;
        }
    };
    let dg = gemm::digest_f16(&out);
    let mut hex = [0u8; 64];
    hex32(&dg, &mut hex);
    let exact_hex = String::from_utf8(hex.to_vec()).unwrap();
    let (gpu_hex, mism, maxu) = match read_file(&dir.join("D_gpu.f16")) {
        Ok(db) if db.len() == m * n * 2 => {
            let gpu: Vec<u16> = db
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut mm = 0usize;
            let mut mu = 0u32;
            for (x, y) in out.iter().zip(&gpu) {
                if x != y {
                    mm += 1;
                    mu = mu.max(gemm::ulp_dist_f16(*x, *y));
                }
            }
            let gh = dyadic_exact::sha256::sha256(&db);
            let mut ghex = [0u8; 64];
            hex32(&gh, &mut ghex);
            (
                Some(String::from_utf8(ghex.to_vec()).unwrap()),
                Some(mm),
                Some(mu),
            )
        }
        _ => (None, None, None),
    };
    let report = json::recompute_report(&json::RecomputeReport {
        dir: &dir.to_string_lossy(),
        m,
        n,
        k,
        alpha_bits,
        b_scale_tail_skipped: tail,
        outputs: summ.outputs,
        inexact_downcasts: summ.inexact,
        scales_on_e4m3_grid: grid_ok,
        sha256_d_exact: &exact_hex,
        sha256_d_gpu: gpu_hex.as_deref(),
        bit_mismatches: mism,
        max_ulp_fp16: maxu,
    });
    println!("{}", report);
    if let Some(want) = get(args, "--expect") {
        if !exact_hex.eq_ignore_ascii_case(want) {
            eprintln!("recompute: digest MISMATCH (want {})", want);
            return 1;
        }
        eprintln!("recompute: digest MATCHES {}", want);
    }
    0
}

fn cmd_law(args: &[String]) -> u8 {
    let Some(ps) = get(args, "--significand") else {
        eprintln!("law: --significand P required");
        return 2;
    };
    let Some(bs) = get(args, "--b") else {
        eprintln!("law: --b required");
        return 2;
    };
    let Ok(p) = ps.parse::<i64>() else {
        eprintln!("law: P must be an integer");
        return 2;
    };
    let Ok(b) = bs.parse::<i64>() else {
        eprintln!("law: b must be an integer");
        return 2;
    };
    // groundbreaking-experiments.md §6: k* ~= (P - b) / log2(5). The division
    // itself is the one place the CLI prints a float — it is a *reporting*
    // boundary, not arithmetic feeding a certificate.
    let kstar = (p - b) as f64 / 5.0f64.log2();
    println!("identity-death k* law (report §6)");
    println!("  significand bits P = {}", p);
    println!("  b                  = {}", b);
    println!("  k* ~= (P-b)/log2(5) = {:.4}", kstar);
    println!("  floor(k*)           = {}", kstar.floor() as i64);
    println!("  worked example: FP32 P=24 with b=16 guard digits -> k* ~= 3.4 -> first flip ~10^3 (observed)");
    0
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(sub) = args.first() else {
        println!("{}", USAGE);
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    let code = match sub.as_str() {
        "convert" => cmd_convert(rest),
        "dot" => cmd_dot(rest),
        "recompute" => cmd_recompute(rest),
        "law" => cmd_law(rest),
        "--help" | "-h" | "help" => {
            println!("{}", USAGE);
            0
        }
        other => {
            eprintln!("unknown subcommand '{}'", other);
            eprintln!("{}", USAGE);
            2
        }
    };
    ExitCode::from(code)
}

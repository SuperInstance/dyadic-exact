//! Hand-rolled `dyadic-exact/v1` JSON report writer (`std` only — same
//! zero-dependency house style as the sibling `uma-guard` / `nvfp4-codec`
//! reports; no serde anywhere in the tree).

use crate::dyadic::Dyadic;
use std::string::String;

/// The schema tag embedded in every emitted document.
pub const SCHEMA: &str = "dyadic-exact/v1";

fn esc(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
}

fn dyadic_fields(d: &Dyadic, out: &mut String) {
    out.push_str(&std::format!(
        "\"mant\":{},\"exp\":{},\"canonical\":\"{}\"",
        d.mantissa(),
        d.exponent(),
        d
    ));
}

/// One exact dot product over values decoded from a named format.
#[allow(clippy::too_many_arguments)]
pub fn dot_report(
    format_name: &str,
    a_bits: &[u64],
    b_bits: &[u64],
    result: &Dyadic,
    f64_bits: u64,
    f64_inexact: bool,
    f16_bits: u16,
    f16_inexact: bool,
) -> String {
    let mut s = String::new();
    s.push_str(&std::format!(
        "{{\"schema\":\"{}\",\"op\":\"dot\",\"format\":\"",
        SCHEMA
    ));
    esc(format_name, &mut s);
    s.push_str("\",\"a_bits\":[");
    for (i, b) in a_bits.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&std::format!("\"{:x}\"", b));
    }
    s.push_str("],\"b_bits\":[");
    for (i, b) in b_bits.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&std::format!("\"{:x}\"", b));
    }
    s.push_str("],\"result\":{");
    dyadic_fields(result, &mut s);
    s.push_str(&std::format!(
        ",\"downcasts\":{{\"f64\":\"{:016x}\",\"f64_inexact\":{},\"f16\":\"{:04x}\",\"f16_inexact\":{}}}",
        f64_bits, f64_inexact, f16_bits, f16_inexact
    ));
    s.push_str("}}");
    s
}

/// The recompute report: everything a determinism-cert consumer needs to
/// re-derive and compare the digest (fields ordered stably).
pub struct RecomputeReport<'a> {
    /// Dump directory reported.
    pub dir: &'a str,
    /// Rows of A.
    pub m: usize,
    /// Rows of B.
    pub n: usize,
    /// Reduction depth.
    pub k: usize,
    /// Global scale as raw f32 bits.
    pub alpha_bits: u32,
    /// Trailing bytes skipped in B_scale.f32 (documented dump bug).
    pub b_scale_tail_skipped: usize,
    /// FP16 outputs produced.
    pub outputs: usize,
    /// Inexact FP16 downcasts among them.
    pub inexact_downcasts: usize,
    /// Whether every scale sat exactly on the e4m3 grid.
    pub scales_on_e4m3_grid: bool,
    /// Lowercase hex sha256 of the recomputed D stream.
    pub sha256_d_exact: &'a str,
    /// sha256 of the device D_gpu.f16 file when present.
    pub sha256_d_gpu: Option<&'a str>,
    /// Bit mismatches exact-vs-GPU when D_gpu.f16 was present.
    pub bit_mismatches: Option<usize>,
    /// Max FP16 ULP distance exact-vs-GPU.
    pub max_ulp_fp16: Option<u32>,
}

/// Render the `dyadic-exact/v1` recompute document.
pub fn recompute_report(r: &RecomputeReport<'_>) -> String {
    let mut s = String::new();
    s.push_str(&std::format!(
        "{{\"schema\":\"{}\",\"op\":\"recompute\",\"dir\":\"",
        SCHEMA
    ));
    esc(r.dir, &mut s);
    s.push_str(&std::format!(
        "\",\"M\":{},\"N\":{},\"K\":{},\"alpha_bits\":\"{:08x}\",\"b_scale_tail_skipped\":{},",
        r.m,
        r.n,
        r.k,
        r.alpha_bits,
        r.b_scale_tail_skipped
    ));
    s.push_str(&std::format!(
        "\"outputs\":{},\"inexact_downcasts\":{},\"scales_on_e4m3_grid\":{},",
        r.outputs,
        r.inexact_downcasts,
        r.scales_on_e4m3_grid
    ));
    s.push_str(&std::format!("\"sha256_D_exact\":\"{}\"", r.sha256_d_exact));
    if let Some(g) = r.sha256_d_gpu {
        s.push_str(&std::format!(",\"sha256_D_gpu\":\"{}\"", g));
    }
    if let Some(mm) = r.bit_mismatches {
        s.push_str(&std::format!(
            ",\"bit_mismatches\":{},\"max_ulp_fp16\":{}",
            mm,
            r.max_ulp_fp16.unwrap_or(0)
        ));
    }
    s.push('}');
    s
}

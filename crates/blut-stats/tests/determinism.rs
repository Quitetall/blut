// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The same input gives the same bits on Linux, Windows and wasm32: no
//! standard-library transcendental call in `src/`, every one through `libm`
//! (`special.rs`), and the constants written out there equal the standard
//! library's.

use std::path::Path;

use blut_stats::special::{EPSILON, SQRT_2, SQRT_2PI, TWO_POW_M53};

/// Calls whose last bits differ between platforms' math libraries, and the
/// constant module whose use would invite them.
const BANNED: &[&str] = &[
    ".ln(",
    ".log(",
    ".log2(",
    ".log10(",
    ".ln_1p(",
    ".exp(",
    ".exp2(",
    ".exp_m1(",
    ".powf(",
    ".powi(",
    ".sqrt(",
    ".cbrt(",
    ".hypot(",
    ".erf",
    ".sin(",
    ".cos(",
    ".tan(",
    ".tanh(",
    ".atan(",
    ".atan2(",
    ".mul_add(",
    ".gamma(",
    ".ln_gamma(",
    "f64::consts::",
    "f32::consts::",
];

/// Each banned call in `text` that is not in a comment, as `line: text`.
fn violations(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        for banned in BANNED {
            if code.contains(banned) {
                out.push(format!("{}: {banned} in {}", n + 1, line.trim()));
            }
        }
    }
    out
}

#[test]
fn src_calls_no_standard_transcendental() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = 0;
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&src).expect("src") {
        let path = entry.expect("entry").path();
        if path.extension().is_some_and(|e| e == "rs") {
            files += 1;
            let text = std::fs::read_to_string(&path).expect("read");
            for v in violations(&text) {
                found.push(format!("{}:{v}", path.display()));
            }
        }
    }
    assert!(files >= 12, "only {files} source files found");
    assert!(
        found.is_empty(),
        "use blut_stats::special (libm) instead:\n{}",
        found.join("\n")
    );
}

/// The probe finds what it looks for: a planted call is reported, one in a
/// comment is not.
#[test]
fn the_probe_catches_a_planted_call() {
    let planted = "fn f(x: f64) -> f64 {\n    x.sqrt() + x.exp()\n}\n// x.ln() in prose\n";
    let found = violations(planted);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found[0].starts_with("2: .exp(") || found[0].starts_with("2: .sqrt("));
    assert!(violations("let e = std::f64::consts::E;").len() == 1);
    assert!(violations("let y = x.erfc();").len() == 1);
}

#[test]
fn the_written_out_constants_equal_the_standard_ones() {
    assert_eq!(SQRT_2, std::f64::consts::SQRT_2);
    // Correctly rounded (mpmath): one unit in the last place above the root
    // of the rounded 2 * PI.
    assert_eq!(SQRT_2PI, 2.506_628_274_631_000_7);
    assert!((SQRT_2PI - (2.0 * std::f64::consts::PI).sqrt()).abs() <= 4.5e-16);
    assert_eq!(EPSILON, f64::EPSILON);
    assert_eq!(TWO_POW_M53, f64::EPSILON / 2.0);
}

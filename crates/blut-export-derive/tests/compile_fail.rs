// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the typed emission refuses at compile time (docs/EXPORT_BOUNDARY.md
//! §7.1, §7.4). Each `ui/*.rs` case must fail with its `.stderr`; the
//! `pass` cases must build. Regenerate the stderr files on the gating
//! toolchain with `TRYBUILD=overwrite`, then read every diff. rustc lists
//! the first types that implement `Classified` in
//! `fail_unclassified_field.stderr`, so a new class in blut-types may
//! change that list: regenerate it then.

#[test]
fn derive_compile_fail() {
    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/ui/fail_*.rs");
    cases.pass("tests/ui/pass_*.rs");
}

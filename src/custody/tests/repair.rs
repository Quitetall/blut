// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge's tests for the export boundary's first repair round
//! (R1, docs/EXPORT_BOUNDARY.md §3.3): a name the walk matches is matched
//! whether or not it is UTF-8.

use serde_json::{Value, json};

use super::world::{World, args, open, reaches};

/// `value`, filled in, judged as the recipe args.
fn judge(w: &World, value: &Value) -> crate::custody::Judgement {
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    w.judge(&args(filled))
}

/// R1.1: a directory entry whose name is not UTF-8 is still an entry. A
/// glob (`n?`) a stage expands, and the entries a stage may name by adding
/// to a name the text spells (`m` read as `m<suffix>`), include it; before
/// the fix the listing dropped it and called itself complete, so a link to
/// a restricted folder hid behind a glob in an open root.
#[cfg(unix)]
#[test]
fn an_entry_whose_name_is_not_utf8_is_matched_by_a_glob_and_by_a_prefix() {
    use std::os::unix::ffi::OsStrExt as _;
    let w = World::new();
    let ward = w.t.join("srv/ward7");
    let odd = |dir: &str, name: &[u8]| w.t.join(dir).join(std::ffi::OsStr::from_bytes(name));
    std::fs::write(w.t.join("srv/open/na"), b"x").expect("a file");
    std::os::unix::fs::symlink(&ward, odd("srv/open", b"n\xe9")).expect("a symlink");
    std::fs::write(w.t.join("work/links/wa"), b"x").expect("a file");
    std::os::unix::fs::symlink(&ward, odd("work/links", b"w\xff")).expect("a symlink");
    std::os::unix::fs::symlink(&ward, odd("srv/open", b"m\xfe")).expect("a symlink");

    let mut failures = Vec::new();
    for value in [
        json!(["python", "train.py", "--data", "{T}/srv/open/n?"]),
        json!("tar czf out.tgz {T}/work/links/w?"),
        json!({"data": "{T}/srv/open/m"}),
    ] {
        let judgement = judge(&w, &value);
        if open(&judgement) || !reaches(&judgement, &ward) {
            failures.push(format!("{value}: {:?}", judgement.reads));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    // The UTF-8 neighbours alone stay Open.
    let clean = World::new();
    std::fs::write(clean.t.join("srv/open/na"), b"x").expect("a file");
    std::fs::write(clean.t.join("work/links/wa"), b"x").expect("a file");
    for value in [
        json!(["python", "train.py", "--data", "{T}/srv/open/n?"]),
        json!("tar czf out.tgz {T}/work/links/w?"),
        json!({"data": "{T}/srv/open/m"}),
    ] {
        let judgement = judge(&clean, &value);
        assert!(open(&judgement), "{value}: {:?}", judgement.verdict);
    }
}

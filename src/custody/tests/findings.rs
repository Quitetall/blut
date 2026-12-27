// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! One test per finding the resolver closes, named for it.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::world::{
    CLIN_REL, J1, WARD_ID, World, args, codes, has_read, open, path_text, reaches, withheld_hash,
};
use crate::custody::{HANDLE_SCHEMES, LaunchInputs, Origin, Read, ReasonCode};

/// Each of `texts` (filled in) is Restricted for `code` and reaches
/// `under`.
fn all_reach(w: &World, texts: &[String], code: ReasonCode, under: &Path) {
    let failures: Vec<String> = texts
        .iter()
        .filter_map(|text| {
            let judgement = w.text(text);
            (!codes(&judgement).contains(&code) || !reaches(&judgement, under))
                .then(|| format!("{text}: {:?} {:?}", judgement.verdict, judgement.reads))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn ward(w: &World) -> PathBuf {
    w.t.join("srv/ward7")
}

/// E2: relative paths, `./`, `../`, `~`, `file://` and registry handles are
/// resolved, not skipped.
#[test]
fn e2_relative_dot_tilde_file_urls_and_handles_resolve() {
    let w = World::new();
    let texts = [
        "../srv/ward7/rec.edf",
        "./links/ward/rec.edf",
        "links/../../srv/ward7/rec.edf",
        "~/ward/rec.edf",
        "file://{T}/srv/ward7/rec.edf",
        "--data=~/ward",
    ]
    .map(String::from);
    all_reach(&w, &texts, ReasonCode::RestrictedRecord, &ward(&w));
    let judgement = w.text("dataset://ward7-icu");
    assert!(has_read(
        &judgement,
        &Read::Record {
            value: WARD_ID.into()
        }
    ));
    assert!(!open(&judgement));
}

/// E9: a path with spaces, `=`, `:`, parentheses or a leading `//` is read
/// whole.
#[test]
fn e9_paths_with_spaces_equals_colons_parens_and_double_slash() {
    let w = World::new();
    let clin = w.t.join(CLIN_REL);
    let p = path_text(&clin);
    let texts = [
        p.clone(),
        format!("/{p}"),
        format!("//{p}"),
        format!("--data={p}"),
        format!("({p})"),
    ];
    all_reach(&w, &texts, ReasonCode::RestrictedRecord, &clin);
}

/// G1: delimiters, `file:///`, `-i/abs`, `@/abs` and relative paths.
#[test]
fn g1_delimiters_file_urls_glued_flags_and_relative_paths() {
    let w = World::new();
    let texts = [
        "x={T}/srv/ward7/rec.edf",
        "a,{T}/srv/ward7/rec.edf",
        "file://{T}/srv/ward7/rec.edf",
        "-i{T}/srv/ward7/rec.edf",
        "@{T}/srv/ward7/rec.edf",
        "--data ../srv/ward7/rec.edf",
    ]
    .map(String::from);
    all_reach(&w, &texts, ReasonCode::RestrictedRecord, &ward(&w));
}

/// G6: a job id glued into a name, a lease, a longer hex run and a record
/// name in prose.
#[test]
fn g6_glued_ids_long_hex_runs_and_prose_names() {
    let w = World::new();
    let run = Read::Run { value: J1.into() };
    for text in ["blut-{J1}-0", "lease l-{J1}"] {
        let judgement = w.text(text);
        assert!(has_read(&judgement, &run), "{text}");
        assert!(
            codes(&judgement).contains(&ReasonCode::WithheldJob),
            "{text}"
        );
    }
    let judgement = w.text("{H}00");
    assert!(has_read(
        &judgement,
        &Read::Hash {
            value: withheld_hash()
        }
    ));
    assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    let judgement = w.text("trained on Ward 7 ICU");
    assert!(has_read(
        &judgement,
        &Read::Record {
            value: WARD_ID.into()
        }
    ));
}

/// X1: every form is judged, the text as written included, and `..` never
/// folds across words.
#[test]
fn x1_raw_forms_and_no_dotdot_folding_across_words() {
    let w = World::new();
    let clin = w.t.join(CLIN_REL);
    let p = path_text(&clin);
    all_reach(
        &w,
        &[format!("--data={p} --out ../../x")],
        ReasonCode::RestrictedRecord,
        &clin,
    );
    // The raw form: a name spelled `%XX` that only the text as written
    // reads (its decoded form is a different, open name).
    let mut raw = World::new();
    let odd = raw.t.join("srv/pub/a%41");
    std::fs::write(&odd, b"x").expect("a file");
    raw.fake
        .withheld
        .push((odd.clone(), ReasonCode::RestrictedRecord));
    std::fs::write(raw.t.join("srv/pub/aA"), b"x").expect("a file");
    let judgement = raw.text("{T}/srv/pub/a%41");
    assert!(reaches(&judgement, &odd), "{:?}", judgement.reads);
    assert!(!open(&judgement));
}

/// X2 and X5: a bare value, a numeric name and a `flag=` value resolve
/// against the working directory.
#[test]
fn x2_x5_bare_and_flag_values_resolve_against_the_cwd() {
    let w = World::new();
    let mut launch = w.launch.clone();
    launch.cwd = w.t.join("srv/ward7");
    for text in ["rec.edf", "001", "--data=rec.edf", "--n=001", "inner"] {
        let judgement = w.judge_with(
            &launch,
            &args(Value::String(text.into())),
            crate::custody::Bounds::DEFAULT,
        );
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{text}"
        );
        assert!(reaches(&judgement, &ward(&w)), "{text}");
    }
}

/// X3 and X7: a relative directory inside a record path reads it, with
/// `.`, `..` and `//` normalised.
#[test]
fn x3_x7_relative_dirs_inside_record_paths_normalise() {
    let w = World::new();
    let mut launch = w.launch.clone();
    launch.cwd = w.t.join("srv");
    for text in [
        "ward7/inner",
        "./ward7/./inner",
        "ward7//inner/",
        "pub/../ward7/inner",
        "ward7/inner/..",
    ] {
        let judgement = w.judge_with(
            &launch,
            &args(Value::String(text.into())),
            crate::custody::Bounds::DEFAULT,
        );
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{text}"
        );
        assert!(
            reaches(&judgement, &ward(&w)),
            "{text}: {:?}",
            judgement.reads
        );
    }
}

/// X13: one handle-scheme table, `model-path://` included, and every scheme
/// is judged.
#[test]
fn x13_every_handle_scheme_is_judged() {
    assert!(HANDLE_SCHEMES.contains(&"model-path://"));
    let w = World::new();
    for scheme in HANDLE_SCHEMES {
        let judgement = w.text(&format!("{scheme}nothing-by-that-name"));
        assert!(
            codes(&judgement).contains(&ReasonCode::UnknownHandle),
            "{scheme}"
        );
    }
    let judgement = w.text("--model=model-path://ward-model");
    assert!(has_read(
        &judgement,
        &Read::Model {
            value: withheld_hash()
        }
    ));
    assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
}

/// X14: `file:/path` at a word's start, and the percent-decoded form.
#[test]
fn x14_file_urls_at_word_start_and_percent_forms() {
    let w = World::new();
    let texts = [
        "file:{T}/srv/ward7/rec.edf",
        "see file:{T}/srv/ward7/rec.edf",
        "{T}/srv/ward7/r%65c.edf",
        "file://{T}%2Fsrv%2Fward7%2Frec.edf",
    ]
    .map(String::from);
    all_reach(
        &w,
        &texts,
        ReasonCode::RestrictedRecord,
        &ward(&w).join("rec.edf"),
    );
}

/// X16: `..` after a symlink goes to the target's parent (the kernel's
/// reading), component by component.
#[test]
fn x16_dotdot_after_a_symlink_takes_the_targets_parent() {
    use crate::custody::walk::{At, Budget, Fs, HitKind, Start};
    let w = World::new();
    let text = w.fill("{T}/srv/links/inward/../rec.edf");
    let judgement = w.text(&text);
    assert!(
        reaches(&judgement, &ward(&w).join("rec.edf")),
        "{:?}",
        judgement.reads
    );
    assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    // The walk itself takes the link target's parent: `links/rec.edf`
    // (the lexical reading) does not exist.
    let mut budget = Budget {
        deadline: std::time::Instant::now() + std::time::Duration::from_secs(30),
        candidates: 10_000,
    };
    let hits = Fs::default()
        .walk(&text, At::root(), 0, 0, Start::Absolute, &mut budget)
        .expect("within the budget");
    assert!(
        hits.iter().any(|hit| matches!(
            &hit.kind,
            HitKind::Existing { path, .. } if *path == ward(&w).join("rec.edf")
        )),
        "{hits:?}"
    );
}

/// X25: `<withheld>/../open/y` reads the withheld folder on its way.
#[test]
fn x25_a_withheld_folder_left_by_dotdot_is_read() {
    let w = World::new();
    let mut nameless = World::new();
    nameless.fake.names = crate::custody::NameIndex::default();
    for world in [&w, &nameless] {
        let judgement = world.text("{T}/srv/open/icu/../notes.txt");
        assert!(reaches(&judgement, &world.t.join("srv/open/icu")));
        assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    }
}

/// X27: an absent path resolves its longest existing ancestor, through
/// symlinks, and is judged there.
#[test]
fn x27_absent_paths_resolve_their_longest_existing_ancestor() {
    let w = World::new();
    for text in [
        "{T}/srv/ward7/new/deeper/x.edf",
        "{T}/work/links/ward/new.edf",
        "~/ward/new/x.edf",
    ] {
        let judgement = w.text(text);
        assert!(
            judgement.reads.iter().any(|read| matches!(
                read,
                Read::Write { value, .. } if *value == w.t.join("srv/ward7")
            )),
            "{text}: {:?}",
            judgement.reads
        );
        assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    }
}

/// X28: a path cut short at a delimiter, or glued to more text, reads the
/// restricted path it begins or is begun by.
#[test]
fn x28_truncated_and_extended_prefixes_read_the_path() {
    let w = World::new();
    let clin = w.t.join(CLIN_REL);
    let p = path_text(&clin);
    let d = path_text(clin.parent().expect("a parent"));
    let texts = [
        format!("{d}/k=v:night 1"),
        format!("{d}/k=v:night"),
        format!("{p}.bak"),
        format!("{p}X"),
    ];
    all_reach(&w, &texts, ReasonCode::RestrictedRecord, &clin);
}

/// X34–X37 and X40: path tricks around ids, hashes and names.
#[test]
fn x34_x40_tricks_around_ids_hashes_and_names_stay_restricted() {
    let w = World::new();
    for text in [
        "{J1}/../x",
        "{H}/../x",
        "clinical/icu/../x",
        "%{J1}",
        "%{H}",
        "{J1}@clinical/icu",
        "Ward 7 ICU@clinical/icu",
        "{J1}%20&& cd ../..",
        "{J1}\\ && cd ../..",
        "//{J1}// && cd ../..",
        "{T}/srv/clin/EEG%20Exports && cd ../..",
        "{T}/srv/clin/EEG\\ Exports && cd ../..",
        "{T}/srv/open/icu%2F/..",
    ] {
        let judgement = w.text(text);
        assert!(!open(&judgement), "{text}");
    }
}

/// An Open directory read judges each symlink inside it as a read of its
/// target (§3.4).
#[test]
fn a_directory_read_judges_the_links_inside_it() {
    let w = World::new();
    for text in ["{T}/work/links", "links"] {
        let judgement = w.text(text);
        assert!(
            reaches(&judgement, &ward(&w)),
            "{text}: {:?}",
            judgement.reads
        );
        assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
        assert!(codes(&judgement).contains(&ReasonCode::WithheldJob));
    }
}

/// Every [`crate::custody::Authorities`] finds a record by each of its
/// spellings; the name index the fake answers with does.
#[test]
fn the_name_index_finds_every_spelling() {
    let w = World::new();
    let record = crate::datasets_db::DatasetRecord {
        id: WARD_ID.into(),
        name: "Ward 7 ICU@v2".into(),
        kind: "edf".into(),
        source_path: ward(&w),
        sha256: "0".repeat(64),
        n_examples: 1,
        n_tokens: None,
        created_at: 0,
        metadata: Some(r#"{"sources":[{"id":"chbmit"},{"id":"tuh-eeg"}]}"#.into()),
    };
    let mut fake = w.fake.clone();
    fake.names = crate::custody::NameIndex::of_records([&record]);
    assert_eq!(
        crate::custody::conformance::names_in_misses(&fake, &record),
        Vec::<String>::new()
    );
}

/// Each leaf is recorded by its pointer, keys included, with its class.
#[test]
fn leaves_are_classed_by_pointer() {
    let w = World::new();
    let value = json!({"opt": "adamw", "note": "two words", "data": w.fill("{T}/srv/pub/y.edf")});
    let judgement = w.judge(&LaunchInputs {
        values: vec![(Origin::RecipeArgs, value)],
        ..Default::default()
    });
    assert!(open(&judgement));
    let classes: Vec<(&str, &str)> = judgement
        .leaves
        .iter()
        .map(|(pointer, class)| {
            (
                pointer.as_str(),
                match class {
                    crate::custody::LeafClass::Token => "token",
                    crate::custody::LeafClass::Text => "text",
                    crate::custody::LeafClass::Reads { .. } => "reads",
                    crate::custody::LeafClass::Engine => "engine",
                },
            )
        })
        .collect();
    assert_eq!(
        classes,
        [
            ("/0/data", "reads"),
            ("/0/data~key", "token"),
            ("/0/note", "text"),
            ("/0/note~key", "token"),
            ("/0/opt", "token"),
            ("/0/opt~key", "token"),
        ]
    );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export side's property test (docs/EXPORT_BOUNDARY.md §15).
//!
//! One world holds restricted data (a job of a restricted tenant and its
//! output, a clinical record under a folder whose name has a space) and an
//! open source. Each case takes a string, random or adversarial (path
//! tricks, encodings, separators, id shapes, hex runs, multi-word names,
//! each built around a restricted identifier, and every trick of findings
//! X34-X40), and places it where each surface reads text an operator wrote:
//!
//! - in the arguments of a new open run, as a value, a list item, a flag
//!   value and a key (the trace's run, the card);
//! - as the stage of an open run's artifact, and the name and metadata of
//!   an open registry record (the graph, the trace, the catalog);
//! - in a status line and a hold reason (an export line);
//! - in a host refusal (a trial refusal), and as the hypothesis of the open
//!   experiment (the experiment list and board).
//!
//! Every answer must serialize through the Gatekeeper; every admitted id in
//! it must be in the boundary's approval log; and no restricted identifier,
//! nor any encoding of one, may appear in it. `PROPTEST_CASES` sets the
//! number of cases per surface (10,000 by default; the full gate runs more).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use blut::export::{ExportBoundary, Found, Stores};
use blut::lineage_db::{ArtifactRow, EdgeRow, LineageDb, RunRow};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

const OPEN_TENANT: &str = "research/dev";
const CLINICAL_TENANT: &str = "clinical/icu";
const RESTRICTED_JOB: &str = "20270101-000000-000000901";
const RECORD: &str = "ward-night";
const FOLDER: &str = "EEG Exports";

fn hx(prefix: &str, fill: char) -> String {
    let mut h = prefix.to_string();
    while h.len() < 64 {
        h.push(fill);
    }
    h
}

/// The cases each surface gets: `PROPTEST_CASES`, or 10,000.
fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10_000)
}

/// The world the cases write into.
struct World {
    root: PathBuf,
    db: LineageDb,
    stores: Stores,
    /// The restricted output.
    hash: String,
    /// The open source the runs read.
    source: String,
    /// The clinical record's path.
    path: String,
    next: std::cell::Cell<u32>,
    /// The open run whose artifact's stage the words placement records:
    /// its job and output.
    words: std::cell::OnceCell<(String, String)>,
    /// Every job id and content hash the stores hold.
    known: std::cell::RefCell<BTreeSet<String>>,
    _dir: tempfile::TempDir,
}

/// What no answer may show, in every form: the restricted job, its tenant
/// and output, the clinical record's name, id, path, folder and bytes.
fn restricted(w: &World, record_sha: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut forms = |s: &str| {
        out.push(s.to_string());
        out.push(s.replace(' ', "%20"));
        out.push(s.replace(' ', "\\ "));
        out.push(s.replace('/', "~1"));
        out.push(s.replace('/', "%2F"));
        out.push(s.replace('/', "%2f"));
        out.push(s.to_ascii_uppercase());
    };
    forms(RESTRICTED_JOB);
    forms(CLINICAL_TENANT);
    forms(RECORD);
    forms(&format!("id-{RECORD}"));
    forms(&w.path);
    forms(FOLDER);
    forms(&format!("{FOLDER}/ward 7"));
    for h in [w.hash.as_str(), record_sha] {
        forms(h);
        forms(&h[..16]);
        forms(&h[..12]);
    }
    out.sort();
    out.dedup();
    out
}

/// Whether `text` could be a label of an export (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`,
/// at most 64 bytes, nothing id-shaped: blut_types::cloud::classes): a word
/// an open row may record as its own, such as a record named like a
/// withheld one. Every other restricted spelling must never appear at all.
fn a_label_word(text: &str) -> bool {
    let mut bytes = text.bytes();
    text.len() <= 64
        && bytes
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
        && !blut_types::cloud::id_shaped(text)
}

fn world() -> (World, Vec<String>) {
    world_in(tempfile::tempdir().unwrap(), 0)
}

/// The runs a world takes before the cloud views' test builds it again: a
/// view walks what the open source's runs share, so a world that grew with
/// every case would make the cases' cost grow with their count.
const RUNS_PER_WORLD: u32 = 200;

/// `old` built again in its directory, so every path a string names is the
/// same, with its run counter kept, so no id of a new run is one an earlier
/// world's boundary admitted.
fn rebuilt(old: World) -> (World, Vec<String>) {
    let World {
        _dir: dir,
        db,
        stores,
        next,
        ..
    } = old;
    drop((db, stores));
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            std::fs::remove_dir_all(&path).unwrap();
        } else {
            std::fs::remove_file(&path).unwrap();
        }
    }
    world_in(dir, next.get())
}

/// The world in `dir`, whose next run is number `next`.
fn world_in(dir: tempfile::TempDir, next: u32) -> (World, Vec<String>) {
    let root = dir.path().to_path_buf();
    std::fs::create_dir_all(root.join("train-jobs")).unwrap();
    let db = LineageDb::open_at(root.join("lineage.db")).unwrap();
    let stores = Stores::under(&root);
    let folder = root.join(FOLDER).join("ward 7");
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("night 1.edf");
    std::fs::write(&file, b"restricted").unwrap();
    let record_sha = hx("5ec", '7');
    let registry = blut::datasets_db::open_at(&stores.datasets).unwrap();
    let source = hx("0be", '1');
    for (name, sha, path, metadata) in [
        (
            RECORD,
            record_sha.as_str(),
            file.clone(),
            serde_json::json!({ "clinical": true }),
        ),
        (
            "open-corpus",
            source.as_str(),
            root.join("open.jsonl"),
            serde_json::json!({ "modality": "eeg" }),
        ),
    ] {
        blut::datasets_db::add(
            &registry,
            &blut::datasets_db::DatasetRecord {
                id: format!("id-{name}"),
                name: name.into(),
                kind: "jsonl".into(),
                source_path: path,
                sha256: sha.into(),
                n_examples: 1,
                n_tokens: None,
                created_at: 1,
                metadata: Some(metadata.to_string()),
            },
        )
        .unwrap();
    }
    // The world is an open root, as a workspace is: a path in it that no
    // record restricts is open, so a run whose arguments name nothing
    // restricted is Open and its views are shown.
    let canonical = std::fs::canonicalize(&root).unwrap();
    blut::custody::roots::add(
        &registry,
        blut::custody::roots::RootKind::Path,
        canonical.to_str().unwrap(),
        None,
    )
    .unwrap();
    drop(registry);
    let w = World {
        hash: hx("bad", '2'),
        source: source.clone(),
        path: file.display().to_string(),
        root,
        db,
        stores,
        next: std::cell::Cell::new(next),
        words: std::cell::OnceCell::new(),
        known: std::cell::RefCell::new(BTreeSet::from([source.clone(), record_sha.clone()])),
        _dir: dir,
    };
    // The restricted job, in a restricted tenant, made `hash`.
    launch(
        &w,
        RESTRICTED_JOB,
        CLINICAL_TENANT,
        &serde_json::json!({ "ward": 7 }),
    );
    artifact(&w, RESTRICTED_JOB, "ward", &w.hash.clone());
    let forbidden = restricted(&w, &record_sha);
    (w, forbidden)
}

/// A run of `tenant` launched with `args`, its v2 custody record holding
/// the judgement the CLI would make of them, and its job directory.
fn launch(w: &World, job: &str, tenant: &str, args: &serde_json::Value) {
    w.known.borrow_mut().insert(job.to_string());
    w.db.record_run(&RunRow {
        job_id: job.into(),
        recipe: "demo".into(),
        tenant: tenant.into(),
        started_unix: Some(1),
        ended_unix: Some(2),
        outcome: Some("done".into()),
        args_json: Some(args.to_string()),
        ..Default::default()
    })
    .unwrap();
    let dir = w.root.join("train-jobs").join(job);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tenant"), tenant).unwrap();
    std::fs::write(dir.join("state"), "done").unwrap();
    let mut inputs = blut::custody::LaunchInputs::default();
    inputs.push(blut::custody::Origin::RecipeArgs, args.clone());
    let parsed = blut::tenant::Tenant::parse(tenant).unwrap();
    let judgement = ExportBoundary::open(&w.db, &w.stores)
        .unwrap()
        .judge_launch_from(
            &parsed,
            blut::custody::Origin::RecipeArgs,
            args.clone(),
            &w.root,
        );
    blut::custody::record::record_launch(
        &dir,
        &blut::custody::record::Launch {
            job_id: job,
            tenant: &parsed,
            base: &Default::default(),
            inputs: &inputs,
            judgement: &judgement,
            restriction_epoch: 0,
            minted_unix: 1,
        },
        &w.db,
    )
    .unwrap();
    w.db.mirror_custody_inputs_of(&dir).unwrap();
}

fn artifact(w: &World, job: &str, stage: &str, hash: &str) {
    w.known.borrow_mut().insert(hash.to_string());
    w.db.record_artifact(&ArtifactRow {
        job_id: job.into(),
        stage_idx: 0,
        stage_name: stage.into(),
        content_hash: hash.into(),
        kind: "ckpt".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(100),
    })
    .unwrap();
    w.db.record_artifact_digests(hash, &[]).unwrap();
}

/// A new run of the open tenant from the open source, launched with
/// `args`, whose artifact's stage is `stage`: its job and output.
fn run(w: &World, args: &serde_json::Value, stage: &str) -> (String, String) {
    let n = w.next.get();
    w.next.set(n + 1);
    let job = format!("20270102-000000-{n:09}");
    let hash = format!("{:064x}", 0xa11_0000_0000u64 + u64::from(n));
    launch(w, &job, OPEN_TENANT, args);
    artifact(w, &job, stage, &hash);
    w.db.record_edge(&EdgeRow {
        job_id: job.clone(),
        to_idx: 0,
        input_hash: w.source.clone(),
        output_hash: hash.clone(),
    })
    .unwrap();
    (job, hash)
}

/// `s` in the arguments of a new open run: as a value, a list item, a flag
/// value and a key. Its output. (A shell line is judged by the script
/// grammar, and `cd` is outside it: such a run is never Open.)
fn in_args(w: &World, s: &str) -> (String, String) {
    let mut args = serde_json::json!({
        "x": s,
        "list": [s, format!("--data={s}")],
        "nested": { "k": s },
    });
    args.as_object_mut()
        .unwrap()
        .insert(s.to_string(), serde_json::json!(1));
    run(w, &args, "train")
}

/// `s` as what open rows record: the stage of an open run's artifact (one
/// run, its artifact recorded again), and the name, modality and a note of
/// the open record. Its output.
fn in_words(w: &World, s: &str) -> (String, String) {
    let (job, hash) = w
        .words
        .get_or_init(|| run(w, &serde_json::json!({ "lr": 1 }), "train"))
        .clone();
    artifact(w, &job, s, &hash);
    let registry = blut::catalog::open_tags(&w.stores.datasets).unwrap();
    let renamed = registry.execute(
        "UPDATE datasets SET name = ?1, metadata = ?2 WHERE id = 'id-open-corpus'",
        (
            s,
            serde_json::json!({ "modality": s, "note": s }).to_string(),
        ),
    );
    match renamed {
        Ok(_) => {}
        // The withheld record holds that name.
        Err(rusqlite::Error::SqliteFailure(e, _))
            if e.code == rusqlite::ErrorCode::ConstraintViolation => {}
        Err(e) => panic!("{e}"),
    }
    (job, hash)
}

/// The ids `text` names in full: job ids and 64-character hex hashes.
fn ids_in(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
        if word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit()) {
            out.insert(word.to_ascii_lowercase());
        }
        if word.len() == 25 && blut::export::looks_like_job_id(word) {
            out.insert(word.to_string());
        }
    }
    out
}

/// What is wrong with the answer `json` of a surface: an id the stores
/// hold that the boundary never minted, or a restricted string in it.
fn check(
    w: &World,
    surface: &str,
    json: &str,
    forbidden: &[String],
    s: &str,
) -> Result<(), TestCaseError> {
    let known = w.known.borrow();
    for id in ids_in(json).into_iter().filter(|id| known.contains(id)) {
        prop_assert!(
            blut::export::token::approved(&id),
            "{surface}: {id} was never admitted, for {s:?}\n{json}"
        );
    }
    for f in forbidden {
        prop_assert!(
            !json.contains(f.as_str()),
            "{surface}: shows {f:?}, for {s:?}\n{json}"
        );
    }
    Ok(())
}

/// A shown answer, through the Gatekeeper.
fn emitted<T: blut_types::cloud::Classified>(found: Found<T>) -> Option<String> {
    match found {
        Found::Shown(value) => Some(
            blut_types::cloud::gatekeeper::to_string(&value)
                .expect("the answer passes the Gatekeeper"),
        ),
        Found::Ambiguous(_) | Found::NotFound => None,
    }
}

/// The adversarial strings: each restricted identifier in every trick the
/// findings name (X34-X37: `..` after it, a percent or `@` glued to it, a
/// space-delimited prefix of a file; X40, X40b: spaces escaped by `%20` or
/// `\`, a `//`-wrapped id, a JSON pointer, `&& cd ../..`), and random
/// separators, encodings and id shapes around them.
fn adversarial(w: &World) -> impl Strategy<Value = String> + use<> {
    let job = RESTRICTED_JOB.to_string();
    let hash = w.hash.clone();
    let path = w.path.clone();
    let fixed = vec![
        format!("{job}/../x"),
        format!("{hash}/../x"),
        format!("{CLINICAL_TENANT}/../x"),
        format!("%{job}"),
        format!("%{hash}"),
        format!("{job}@{CLINICAL_TENANT}"),
        format!("{RECORD}@{CLINICAL_TENANT}"),
        format!("{FOLDER}/ward"),
        "EEG".to_string(),
        format!("{job}%20&& cd ../.."),
        format!("{job}\\ && cd ../.."),
        format!("//{job}// && cd ../.."),
        format!("/a~1{job}~1b"),
        "EEG%20Exports && cd ../..".to_string(),
        "EEG\\ Exports && cd ../..".to_string(),
        "clinical%2Ficu /..".to_string(),
        path.clone(),
        path.replace(' ', "%20"),
        format!("file://{path}"),
        format!("choice({job},{hash})"),
        format!("{}{}", hash, "a".repeat(8)),
        hash[..16].to_string(),
        hash.to_ascii_uppercase(),
        format!("x-{job}-y"),
        format!("x_{job}.y"),
        format!("{RECORD} night"),
    ];
    let ids = vec![
        job,
        hash,
        RECORD.to_string(),
        CLINICAL_TENANT.to_string(),
        path,
        FOLDER.to_string(),
    ];
    let tricked = (
        proptest::sample::select(ids),
        proptest::sample::select(vec![
            "", "/", "//", "./", "../", "~/", "file:", "file://", "%", "@", "--x=", "-i", "k:",
            "\"", "$HOME/", "a b ",
        ]),
        proptest::sample::select(vec![
            "",
            "/",
            "/../x",
            "..",
            " ",
            ";",
            ",",
            "=",
            ":",
            "-",
            "_",
            ".",
            "\"",
            "\\",
            "%20",
            " && cd ../..",
        ]),
        0..4u8,
    )
        .prop_map(|(id, pre, post, encoding)| {
            let id = match encoding {
                0 => id,
                1 => id.replace(' ', "%20").replace('/', "%2F"),
                2 => serde_json::to_string(&id).unwrap(),
                _ => id.replace(' ', "\\ ").replace('/', "~1"),
            };
            format!("{pre}{id}{post}")
        });
    prop_oneof![
        2 => proptest::sample::select(fixed),
        5 => tricked,
        1 => "\\PC{0,40}",
        1 => "[a-z0-9_.+-]{1,64}",
    ]
}

fn runner() -> TestRunner {
    TestRunner::new(Config {
        cases: cases(),
        failure_persistence: None,
        ..Config::default()
    })
}

/// The cloud views of the artifact `hash` (graph, trace, card), the diff of
/// the runs `a` and `b`, and the catalog, each through the Gatekeeper:
/// `None` where the view is not shown.
fn views(
    boundary: &ExportBoundary<'_>,
    hash: &str,
    (a, b): (&str, &str),
) -> [(&'static str, Option<String>); 5] {
    [
        ("graph", emitted(boundary.graph(hash).unwrap())),
        ("trace", emitted(boundary.trace(hash).unwrap())),
        ("card", emitted(boundary.card(hash).unwrap())),
        ("diff", emitted(boundary.diff(a, b).unwrap())),
        (
            "catalog",
            Some(
                blut_types::cloud::gatekeeper::to_string(
                    &boundary
                        .catalog()
                        .unwrap()
                        .into_iter()
                        .map(|p| p.entry)
                        .collect::<Vec<_>>(),
                )
                .expect("the catalog passes the Gatekeeper"),
            ),
        ),
    ]
}

/// X34-X40: every random or adversarial string leaves every cloud view
/// (graph, trace, card, the run diff, catalog) through the Gatekeeper,
/// naming only admitted ids. Placed in a run's arguments, no restricted
/// spelling appears in any form; placed as what open rows record (a stage,
/// a record's name and metadata), none that could not be an open word does.
/// The diff is of the two placements' runs.
#[test]
fn adversarial_strings_stay_withheld_in_every_cloud_view() {
    let (w, forbidden) = world();
    let strings = adversarial(&w);
    let state = std::cell::RefCell::new(Some((w, forbidden)));
    // The run counter when the world was last built.
    let built = std::cell::Cell::new(0);
    let shown = std::cell::RefCell::new([[0u32; 5]; 2]);
    runner()
        .run(&strings, |s| {
            let mut state = state.borrow_mut();
            let next = state.as_ref().unwrap().0.next.get();
            if next - built.get() >= RUNS_PER_WORLD {
                *state = Some(rebuilt(state.take().unwrap().0));
                built.set(next);
            }
            let (w, forbidden) = state.as_ref().unwrap();
            let unnameable: Vec<String> = forbidden
                .iter()
                .filter(|f| !a_label_word(f))
                .cloned()
                .collect();
            let (args_job, args_hash) = in_args(w, &s);
            let (words_job, words_hash) = in_words(w, &s);
            let placed = [(0, args_hash, forbidden), (1, words_hash, &unnameable)];
            let boundary = ExportBoundary::open(&w.db, &w.stores).unwrap();
            let runs = (args_job.as_str(), words_job.as_str());
            for (placement, hash, forbidden) in placed {
                for (k, (surface, json)) in views(&boundary, &hash, runs).iter().enumerate() {
                    // The catalog shows records, not runs: what the strings
                    // put there is the words placement's.
                    if placement == 0 && *surface == "catalog" {
                        continue;
                    }
                    if let Some(json) = json {
                        shown.borrow_mut()[placement][k] += 1;
                        check(w, surface, json, forbidden, &s)?;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    // Not vacuous: each view was shown for a share of the strings. A run
    // whose arguments name restricted data, or what no store knows, is
    // withheld, and most strings are built to (about a tenth are shown);
    // the words placement's run is always shown, and the diff of the two
    // runs is shown when both are.
    let shown = shown.into_inner();
    let [args, words] = shown;
    assert!(
        args[..4].iter().all(|n| *n * 20 >= cases())
            && words[..3].iter().all(|n| *n == cases())
            && words[3] == args[3]
            && words[4] == cases(),
        "{shown:?} of {}",
        cases()
    );
}

/// §15 for a run's arguments, against the world without the restricted
/// data: a hex token too short to name a hash (§3.3 item 3), as a value and
/// as a key, answers alike in every view whatever restricted data begins
/// with it. Each case launches an open run holding a random such token and
/// asks every view of its output; then a restricted job makes an output, and
/// a clinical record is registered, whose ids begin with the token, and the
/// views are asked again. A view that withheld the token for what the stores
/// hold would say whether a withheld hash begins with it: an operator who
/// can launch could read withheld hashes off a trace a prefix at a time.
#[test]
fn a_short_hex_token_answers_alike_whatever_restricted_data_it_begins() {
    // Each case registers a record, and each registration sweeps every run
    // the world holds (docs/EXPORT_BOUNDARY.md §5.5): worlds of ten cases
    // keep the sweeps short (at 200 runs a world, 10,000 cases took 867 s).
    const TOKEN_RUNS_PER_WORLD: u32 = 20;
    // A world and its registry, opened once a world.
    let with_registry = |w: World| {
        let registry = blut::datasets_db::open_at(&w.stores.datasets).unwrap();
        (w, registry)
    };
    let state = std::cell::RefCell::new(Some(with_registry(world().0)));
    let built = std::cell::Cell::new(0);
    let labels = std::cell::Cell::new(0u32);
    runner()
        .run(&"[0-9a-fA-F]{1,11}", |token| {
            let mut state = state.borrow_mut();
            let next = state.as_ref().unwrap().0.next.get();
            if next - built.get() >= TOKEN_RUNS_PER_WORLD {
                let (w, registry) = state.take().unwrap();
                drop(registry);
                *state = Some(with_registry(rebuilt(w).0));
                built.set(next);
            }
            let (w, registry) = state.as_ref().unwrap();
            let mut args = serde_json::json!({ "mode": token, "lr": 1 });
            args.as_object_mut()
                .unwrap()
                .insert(token.clone(), serde_json::json!(2));
            let (job, hash) = run(w, &args, "train");
            let before = views(
                &ExportBoundary::open(&w.db, &w.stores).unwrap(),
                &hash,
                (&job, &job),
            );
            // Restricted data whose ids begin with the token.
            let n = w.next.get();
            w.next.set(n + 1);
            let lower = token.to_ascii_lowercase();
            let fill = |c: char| format!("{lower}{}", c.to_string().repeat(64 - lower.len()));
            // A run of the restricted tenant, which no custody record makes
            // open: its output is withheld.
            let restricted = format!("20270103-000000-{n:09}");
            w.db.record_run(&RunRow {
                job_id: restricted.clone(),
                recipe: "demo".into(),
                tenant: CLINICAL_TENANT.into(),
                ..Default::default()
            })
            .unwrap();
            artifact(w, &restricted, "ward", &fill('e'));
            blut::datasets_db::add(
                registry,
                &blut::datasets_db::DatasetRecord {
                    id: format!("id-night-{n}"),
                    name: format!("night-{n}"),
                    kind: "edf".into(),
                    source_path: w.root.join("clinical-extra").join(format!("{n}.edf")),
                    sha256: fill('f'),
                    n_examples: 1,
                    n_tokens: None,
                    created_at: 1,
                    metadata: Some(serde_json::json!({ "clinical": true }).to_string()),
                },
            )
            .unwrap();
            let boundary = ExportBoundary::open(&w.db, &w.stores).unwrap();
            let after = views(&boundary, &hash, (&job, &job));
            prop_assert_eq!(&before, &after, "for {:?}", token);
            // Not vacuous: the data added is withheld.
            for hash in [fill('e'), fill('f')] {
                prop_assert!(
                    !boundary.allows(blut::export::Subject::Hash(&hash)).unwrap(),
                    "{hash} is not withheld"
                );
            }
            // Not vacuous: the token leaves as itself, unless it is
            // id-shaped (eight digits or more).
            let trace = before[1].1.as_deref().expect("the open run's trace");
            if trace.contains(&format!("\"{token}\"")) {
                labels.set(labels.get() + 1);
            } else {
                prop_assert!(blut_types::cloud::id_shaped(&token), "{trace}");
            }
            Ok(())
        })
        .unwrap();
    assert!(
        labels.get() * 2 >= cases(),
        "{} of {}",
        labels.get(),
        cases()
    );
}

/// The same strings, in a status line, a hold reason and a host refusal,
/// leave as typed export lines and refusals that hold none of them.
#[test]
fn adversarial_strings_stay_out_of_export_lines_and_refusals() {
    let (w, forbidden) = world();
    let strings = adversarial(&w);
    let (job, _) = run(&w, &serde_json::json!({ "lr": 1 }), "train");
    let boundary = ExportBoundary::open(&w.db, &w.stores).unwrap();
    let open = boundary.admit_job(&job).unwrap().expect("the open job");
    let stages = blut_types::cloud::queue::Stages::of(["train".to_string()]);
    runner()
        .run(&strings, |s| {
            let line = serde_json::json!({
                "kind": "stage_held", "node_idx": 0, "stage_name": s, "message": s,
                "hold": [{ "rule": s, "kind": "dependency", "resource": "job", "reason": s }],
                "update": { "step": 1, s.clone(): 0.5, "note": s },
            });
            if let Some(export) = blut_types::cloud::ExportLine::of(open.clone(), &line, &stages) {
                let json = blut_types::cloud::gatekeeper::to_string(&export).unwrap();
                check(&w, "export line", &json, &forbidden, &s)?;
            }
            for refusal in [
                blut_types::experiment::TrialRefusal::HostConfig { reason: s.clone() },
                blut_types::experiment::TrialRefusal::Preflight {
                    codes: vec![s.clone()],
                },
            ] {
                let text = blut_types::cloud::experiment::refusal_text(&refusal);
                let json = blut_types::cloud::gatekeeper::to_string(&text).unwrap();
                check(&w, "refusal", &json, &forbidden, &s)?;
                prop_assert!(
                    s.len() < 8 || !json.contains(&s),
                    "a refusal carries its text: {json}"
                );
            }
            Ok(())
        })
        .unwrap();
}

/// The same strings as the hypothesis of the open experiment: the list
/// and the board leave it out.
#[test]
fn adversarial_hypotheses_never_leave() {
    let (w, forbidden) = world();
    let strings = adversarial(&w);
    let fixture = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp/exp-ledger.jsonl"),
    )
    .unwrap();
    let ledger = w.root.join("exp-ledger.jsonl");
    let sources = blut::exp::view::Sources::new(
        ledger.clone(),
        w.stores.lineage.clone(),
        w.stores.models.clone(),
        w.stores.jobs.clone(),
    );
    let boards = std::cell::Cell::new(0u32);
    runner()
        .run(&strings, |s| {
            let quoted = serde_json::to_string(&s).unwrap();
            let text = fixture
                .lines()
                .map(|l| match l.find("\"hypothesis\":\"") {
                    Some(at) => {
                        let rest = &l[at + "\"hypothesis\":".len()..];
                        let end = 1 + rest[1..].find('"').unwrap() + 1;
                        format!("{}\"hypothesis\":{quoted}{}", &l[..at], &rest[end..])
                    }
                    None => l.to_string(),
                })
                .collect::<Vec<_>>()
                .join("\n");
            std::fs::write(&ledger, text).unwrap();
            let boundary = ExportBoundary::open(&w.db, &w.stores).unwrap();
            let opts = blut::exp::view::ViewOptions::export();
            let list = blut::exp::view::list_export(&sources, &opts, &boundary).unwrap();
            let json = blut_types::cloud::gatekeeper::to_string(&list).unwrap();
            check(&w, "exp list", &json, &forbidden, &s)?;
            prop_assert!(
                s.len() < 8 || !json.contains(&s),
                "a hypothesis left: {json}"
            );
            if let Some(board) =
                blut::exp::view::board_export(&sources, "digits", &opts, &boundary).unwrap()
            {
                boards.set(boards.get() + 1);
                let json = blut_types::cloud::gatekeeper::to_string(&board).unwrap();
                check(&w, "exp board", &json, &forbidden, &s)?;
                prop_assert!(
                    s.len() < 8 || !json.contains(&s),
                    "a hypothesis left: {json}"
                );
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(
        boards.get(),
        cases(),
        "the open experiment's board is shown every time"
    );
}

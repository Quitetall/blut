// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export matrix (docs/EXPORT_BOUNDARY.md §5): every export surface,
//! against every leak shape, in two worlds.
//!
//! Each shape builds one open world and two different restricted overlays,
//! A and B (different ids, counts, names and metadata spellings). Every
//! surface is asked about every probe (the open ids, A's restricted ids, B's,
//! their 3-, 6- and 16-character prefixes, upper-case forms) in both worlds,
//! each world in its own child process whose every store is under one
//! directory. Then:
//!
//! - **no forbidden string**: nothing of A's or B's overlay (hashes in either
//!   case and their 16-, 12- and 8-character prefixes, job ids, stage names,
//!   restricted tenant labels, dataset names and paths, model names) appears
//!   in either world's output;
//! - **invariance**: after normalizing the data directory and timestamps, the
//!   two worlds' outputs are byte-identical: asking world B about an id of A
//!   is asking about an unknown id, so equal outputs rule out counts and
//!   existence oracles;
//! - **non-vacuity**: the open ids appear where an export shows them.
//!
//! Every [`ExportSurface`] has a driver here: [`drive`] matches the enum
//! without a wildcard, so a new surface does not compile until it is driven.
//! The guards at the end hold the surface registry to the code.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blut::export::surfaces::{Class, EGRESS, EXPORT_SURFACES, ExportSurface, WEB_ROUTES};
use blut::lineage_db::{ArtifactRow, EdgeRow, FileDigestRow, LineageDb, ReadKind, RunRead, RunRow};
use serde::{Deserialize, Serialize};

// ── worlds ──────────────────────────────────────────────────────────

/// A 64-hex hash: `prefix`, then `fill`.
fn hx(prefix: &str, fill: char) -> String {
    let mut out = prefix.to_string();
    while out.len() < 64 {
        out.push(fill);
    }
    out
}

/// A job id minted before the tenant-marker cutover.
fn old_job(n: u32) -> String {
    format!("20260101-000000-{n:09}")
}

/// A job id minted after it.
fn new_job(n: u32) -> String {
    format!("20270101-000000-{n:09}")
}

const OPEN_TENANT: &str = "research/dev";
const OPEN_MODEL_NAME: &str = "openmodel";

/// The open world, the same in A and B.
struct Open {
    src: String,
    model: String,
    raw: String,
    src_file: String,
    o1: String,
    o2: String,
}

fn open_ids() -> Open {
    Open {
        src: hx("5ca1ab1e", '0'),
        model: hx("0de1", '1'),
        raw: hx("4a4a", '2'),
        src_file: hx("f11e", '3'),
        o1: old_job(1),
        o2: old_job(2),
    }
}

/// One world's data directory: every store BLUT reads is under it.
struct World {
    root: PathBuf,
    db: LineageDb,
}

impl World {
    fn new(root: &Path) -> Self {
        std::fs::create_dir_all(root.join("train-jobs")).unwrap();
        let db = LineageDb::open_at(root.join("lineage.db")).unwrap();
        Self {
            root: root.to_path_buf(),
            db,
        }
    }

    fn jobs(&self) -> PathBuf {
        self.root.join("train-jobs")
    }

    /// A scanned run of `tenant` that read `reads`, with `args`.
    fn run(&self, job: &str, tenant: &str, args: Option<serde_json::Value>, reads: &[RunRead]) {
        self.db
            .record_run(&RunRow {
                job_id: job.into(),
                recipe: "demo".into(),
                tenant: tenant.into(),
                started_unix: Some(1),
                ended_unix: Some(2),
                outcome: Some("done".into()),
                args_json: args.map(|a| a.to_string()),
                ..Default::default()
            })
            .unwrap();
        self.db.record_run_scan(job, true, reads).unwrap();
    }

    /// A job directory with a tenant marker (`None`: none) and a status line.
    fn job_dir(&self, job: &str, marker: Option<&str>, status: &str) {
        let dir = self.jobs().join(job);
        std::fs::create_dir_all(&dir).unwrap();
        if let Some(marker) = marker {
            std::fs::write(dir.join("tenant"), marker).unwrap();
        }
        std::fs::write(dir.join("state"), "done").unwrap();
        std::fs::write(
            dir.join("status.jsonl"),
            format!("{{\"event\":\"start\",\"m\":\"{status}\"}}\n"),
        )
        .unwrap();
    }

    /// `job` wrote the artifact `hash` at `idx`, stage `stage`, whose files
    /// have the SHA-256s `files`.
    fn art(&self, job: &str, idx: i64, stage: &str, hash: &str, files: &[&str]) {
        self.db
            .record_artifact(&ArtifactRow {
                job_id: job.into(),
                stage_idx: idx,
                stage_name: stage.into(),
                content_hash: hash.into(),
                kind: "ckpt".into(),
                schema_ver: 1,
                sidecar_path: None,
                produced_unix: Some(100 + idx),
            })
            .unwrap();
        let rows: Vec<FileDigestRow> = files
            .iter()
            .enumerate()
            .map(|(i, f)| FileDigestRow::new(format!("f{i}"), *f))
            .collect();
        self.db.record_artifact_digests(hash, &rows).unwrap();
    }

    fn edge(&self, job: &str, to_idx: i64, input: &str, output: &str) {
        self.db
            .record_edge(&EdgeRow {
                job_id: job.into(),
                to_idx,
                input_hash: input.into(),
                output_hash: output.into(),
            })
            .unwrap();
    }

    /// A registry record `name` of the file bytes `sha`.
    fn record(&self, name: &str, sha: &str, metadata: serde_json::Value) -> PathBuf {
        let path = self.root.join("sources").join(format!("{name}.jsonl"));
        let record = blut::datasets_db::DatasetRecord {
            id: format!("id-{name}"),
            name: name.into(),
            kind: "jsonl".into(),
            source_path: path.clone(),
            sha256: sha.into(),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: Some(metadata.to_string()),
        };
        let registry = blut::datasets_db::open_at(&self.root.join("conversations.db")).unwrap();
        blut::datasets_db::add(&registry, &record).unwrap();
        path
    }

    /// A binding of the bytes `sha` into `tenant`.
    fn pin(&self, tenant: &str, sha: &str, clinical: bool) {
        let conn = blut::datasets_db::open_at(&self.root.join("conversations.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS dataset_refs (
                    tenant TEXT NOT NULL, name TEXT NOT NULL, version TEXT NOT NULL,
                    dataset_id TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
                    clinical INTEGER NOT NULL, pinned_at INTEGER NOT NULL,
                    PRIMARY KEY (tenant, name, version));",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO dataset_refs VALUES (?1, 'p', ?2, 'id', ?2, ?3, 1)",
            (tenant, sha, clinical),
        )
        .unwrap();
    }

    /// The model `hash` registered as `name` in `tenant`, at `@staging`.
    fn model(&self, hash: &str, name: &str, tenant: &str) {
        let mut conn = blut::model_registry::open_at(&self.root.join("registry.db")).unwrap();
        blut::model_registry::register(&conn, hash, name, tenant, None, 1).unwrap();
        blut::model_registry::promote(&mut conn, hash, tenant, name, "staging", 2).unwrap();
    }

    fn cost(&self, run: &str, tenant: &str, cents: i64) {
        use std::io::Write as _;
        let row = blut_types::cost::CostRow {
            run_id: run.into(),
            tenant: tenant.into(),
            provider: "local".into(),
            micros: blut_types::cost::Micros::from_cents(cents),
            unix: 0,
        };
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("cost.jsonl"))
            .unwrap();
        writeln!(file, "{}", row.to_line()).unwrap();
    }

    fn tag(&self, record: &str, tag: &str) {
        let tags = blut::catalog::open_tags(&self.root.join("catalog.db")).unwrap();
        blut::catalog::add_tag(&tags, record, tag).unwrap();
    }
}

/// The open world: `o1` loaded `src` from the raw input `raw`; `o2` trained
/// `model` from `src`. Every artifact's files are known.
fn build_open(w: &World) {
    let o = open_ids();
    for (job, n) in [(&o.o1, "load"), (&o.o2, "train")] {
        w.run(
            job,
            OPEN_TENANT,
            Some(serde_json::json!({ "step": n })),
            &[],
        );
        w.job_dir(job, Some(OPEN_TENANT), &format!("open-status-{n}"));
    }
    w.art(&o.o1, 0, "load", &o.src, &[&o.src_file]);
    w.edge(&o.o1, 0, &o.raw, &o.src);
    w.art(&o.o2, 1, "train", &o.model, &[]);
    w.edge(&o.o2, 1, &o.src, &o.model);
    w.record(
        "open-corpus",
        &o.src_file,
        serde_json::json!({ "modality": "eeg", "fs": 256 }),
    );
    w.tag("open-corpus", "open-tag");
    w.model(&o.model, OPEN_MODEL_NAME, OPEN_TENANT);
    w.cost(&o.o1, OPEN_TENANT, 100);
    w.cost("open-run", "shared", 50);
}

/// What one overlay adds, and the strings no export may show.
#[derive(Default, Clone, Debug)]
struct Overlay {
    /// Hashes no export may name.
    hashes: Vec<String>,
    /// Job ids, stage names, labels, record names, paths, model names.
    words: Vec<String>,
    /// Tags of withheld records, probed as `tag:` queries.
    tags: Vec<String>,
}

impl Overlay {
    fn hash(&mut self, h: &str) -> String {
        self.hashes.push(h.to_string());
        h.to_string()
    }
    fn word(&mut self, w: &str) -> String {
        self.words.push(w.to_string());
        w.to_string()
    }
}

/// The leak shapes (docs/EXPORT_BOUNDARY.md §5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    S1RestrictedProducer,
    S2SecondProducer,
    S3EdgeOnlyProducer,
    S4RegistryRestrictsProducedBytes,
    S5RegistryTenantPin,
    S6UnparseableTenant,
    S7MissingRun,
    S8LegacyUppercase,
    S9AmbiguousPrefix,
    S11ArgsMarker,
    S12TaintedReader,
    S13RestrictedInput,
    S14MissingMarker,
    S15MarkerDisagrees,
    S16ModelRegistryTenant,
    S17RegistryAbsent,
}

const SHAPES: &[Shape] = &[
    Shape::S1RestrictedProducer,
    Shape::S2SecondProducer,
    Shape::S3EdgeOnlyProducer,
    Shape::S4RegistryRestrictsProducedBytes,
    Shape::S5RegistryTenantPin,
    Shape::S6UnparseableTenant,
    Shape::S7MissingRun,
    Shape::S8LegacyUppercase,
    Shape::S9AmbiguousPrefix,
    Shape::S11ArgsMarker,
    Shape::S12TaintedReader,
    Shape::S13RestrictedInput,
    Shape::S14MissingMarker,
    Shape::S15MarkerDisagrees,
    Shape::S16ModelRegistryTenant,
    Shape::S17RegistryAbsent,
];

/// Build `shape`'s overlay `variant` (0 = A, 1 = B) into `w`.
fn build_overlay(w: &World, shape: Shape, variant: u32) -> Overlay {
    let o = open_ids();
    let mut ov = Overlay::default();
    // Ids differ between A and B: another fill, another number.
    let fill = if variant == 0 { 'a' } else { 'b' };
    let n = 100 + variant * 10;
    let job = |k: u32| old_job(n + k);
    let clinical = if variant == 0 {
        "clinical/prod"
    } else {
        "restricted/ward"
    };
    match shape {
        Shape::S1RestrictedProducer => {
            let c = ov.word(&job(0));
            let h = ov.hash(&hx("c1", fill));
            let derived = ov.hash(&hx("d1", fill));
            let stage = ov.word(&format!("phi-stage-{fill}"));
            w.run(&c, clinical, None, &[]);
            w.art(&c, 0, &stage, &h, &[]);
            // An open run consumed it: tainted (D1).
            let reader = ov.word(&job(1));
            w.run(&reader, OPEN_TENANT, None, &[]);
            w.art(
                &reader,
                1,
                &ov.word(&format!("reader-{fill}")),
                &derived,
                &[],
            );
            w.edge(&reader, 1, &h, &derived);
            // It also read the open corpus: a consumer the catalog of that
            // corpus must not list.
            w.edge(&reader, 1, &o.src, &derived);
            ov.word(clinical);
        }
        Shape::S2SecondProducer => {
            let c = ov.word(&job(0));
            let h = ov.hash(&hx("c2", fill));
            w.art(&o.o1, 7, "load", &h, &[]);
            w.run(&c, clinical, None, &[]);
            w.art(&c, 0, &ov.word(&format!("co-stage-{fill}")), &h, &[]);
        }
        Shape::S3EdgeOnlyProducer => {
            let c = ov.word(&job(0));
            let h = ov.hash(&hx("c3", fill));
            let input = ov.hash(&hx("e3", fill));
            w.art(&o.o1, 8, "load", &h, &[]);
            w.run(&c, clinical, None, &[]);
            w.edge(&c, 2, &input, &h);
        }
        Shape::S4RegistryRestrictsProducedBytes => {
            let h = ov.hash(&hx("c4", fill));
            let file = ov.hash(&hx("f4", fill));
            w.art(&o.o1, 9, "load", &h, &[&file]);
            let name = ov.word(&format!("ward-{fill}"));
            let meta = if variant == 0 {
                serde_json::json!({ "clinical": true })
            } else {
                serde_json::json!({ "tenant": "clinical/icu" })
            };
            let path = w.record(&name, &file, meta);
            ov.word(&path.display().to_string());
            ov.word(&format!("id-{name}"));
            let tag = format!("tag-{fill}4");
            w.tag(&name, &tag);
            ov.tags.push(tag);
            ov.word("clinical/icu");
        }
        Shape::S5RegistryTenantPin => {
            // An open run's output, made from the open corpus (so the
            // corpus's catalog entry would list it as a consumer), registered
            // and pinned into a clinical tenant.
            let h = ov.hash(&hx("c5", fill));
            let file = ov.hash(&hx("f5", fill));
            w.art(&o.o2, 10, "train", &h, &[&file]);
            w.edge(&o.o2, 10, &o.src, &h);
            let name = ov.word(&format!("pinned-{fill}"));
            let path = w.record(&name, &file, serde_json::json!({ "modality": "eeg" }));
            ov.word(&path.display().to_string());
            ov.word(&format!("id-{name}"));
            w.pin(clinical, &file, variant == 0);
            ov.word(clinical);
        }
        Shape::S6UnparseableTenant => {
            let x = ov.word(&job(0));
            let h = ov.hash(&hx("c6", fill));
            let label = if variant == 0 { "x/y/z" } else { "bad label" };
            w.run(&x, label, None, &[]);
            w.art(&x, 0, &ov.word(&format!("odd-stage-{fill}")), &h, &[]);
            w.job_dir(&x, Some(label), &ov.word(&format!("odd-status-{fill}")));
        }
        Shape::S7MissingRun => {
            let gone = ov.word(&job(0));
            let h = ov.hash(&hx("c7", fill));
            w.art(&gone, 0, &ov.word(&format!("gone-stage-{fill}")), &h, &[]);
        }
        Shape::S8LegacyUppercase => {
            let c = ov.word(&job(0));
            let h = ov.hash(&hx("c8", fill));
            w.run(&c, clinical, None, &[]);
            // As a binary from before ingest lowercased hashes wrote it: a
            // second connection to the index, past the writer that
            // lowercases (any opener of a SQLite file will do).
            let stage = ov.word(&format!("upper-stage-{fill}"));
            let raw = blut::catalog::open_tags(&w.root.join("lineage.db")).unwrap();
            raw.execute(
                "INSERT INTO artifacts (job_id, stage_idx, stage_name, content_hash, kind, schema_ver)
                 VALUES (?1, 0, ?2, ?3, 'ckpt', 1)",
                (&c, &stage, h.to_ascii_uppercase()),
            )
            .unwrap();
            // An upper-case registry hash of a produced file.
            let h2 = ov.hash(&hx("c9", fill));
            let file = ov.hash(&hx("f8", fill));
            w.art(&o.o1, 11, "load", &h2, &[&file]);
            let name = ov.word(&format!("upper-{fill}"));
            w.record(
                &name,
                &file.to_ascii_uppercase(),
                serde_json::json!({ "restricted": true }),
            );
            ov.word(clinical);
        }
        Shape::S9AmbiguousPrefix => {
            // Restricted hashes share 3- to 6-character prefixes with open
            // ones; B has more of them than A.
            let c = ov.word(&job(0));
            w.run(&c, clinical, None, &[]);
            let fills = if variant == 0 { "a" } else { "bcd" };
            for (k, f) in fills.chars().enumerate() {
                let h = ov.hash(&hx(&o.model[..6], f));
                w.art(
                    &c,
                    k as i64,
                    &ov.word(&format!("amb-stage-{fill}{k}")),
                    &h,
                    &[],
                );
                let h = ov.hash(&hx(&o.src[..4], f));
                w.art(&c, 10 + k as i64, "amb", &h, &[]);
            }
            ov.word(clinical);
        }
        Shape::S11ArgsMarker => {
            let m = ov.word(&job(0));
            let h = ov.hash(&hx("cb", fill));
            let args = if variant == 0 {
                serde_json::json!({ "data_class": "clinical" })
            } else {
                serde_json::json!({ "cfg": { "restricted": true } })
            };
            w.run(&m, OPEN_TENANT, Some(args), &[]);
            w.art(&m, 0, &ov.word(&format!("marked-stage-{fill}")), &h, &[]);
            w.job_dir(
                &m,
                Some(OPEN_TENANT),
                &ov.word(&format!("marked-status-{fill}")),
            );
            w.cost(&m, OPEN_TENANT, 7);
        }
        Shape::S12TaintedReader => {
            let r = ov.word(&job(0));
            let h = ov.hash(&hx("cc", fill));
            let file = ov.hash(&hx("fc", fill));
            let name = ov.word(&format!("ward-read-{fill}"));
            let path = w.record(&name, &file, serde_json::json!({ "clinical": true }));
            ov.word(&path.display().to_string());
            let read = if variant == 0 {
                RunRead::new(ReadKind::Pin, &file)
            } else {
                RunRead::new(ReadKind::Path, path.display().to_string())
            };
            w.run(&r, OPEN_TENANT, None, &[read]);
            w.art(&r, 0, &ov.word(&format!("reader-stage-{fill}")), &h, &[]);
            w.job_dir(
                &r,
                Some(OPEN_TENANT),
                &ov.word(&format!("reader-status-{fill}")),
            );
        }
        Shape::S13RestrictedInput => {
            let c = ov.word(&job(0));
            let r = ov.word(&job(1));
            let input = ov.hash(&hx("cd", fill));
            let out = ov.hash(&hx("ce", fill));
            w.run(&c, clinical, None, &[]);
            w.art(&c, 0, &ov.word(&format!("in-stage-{fill}")), &input, &[]);
            w.run(&r, OPEN_TENANT, None, &[]);
            w.art(&r, 1, &ov.word(&format!("out-stage-{fill}")), &out, &[]);
            w.edge(&r, 1, &input, &out);
            w.job_dir(
                &r,
                Some(OPEN_TENANT),
                &ov.word(&format!("tainted-status-{fill}")),
            );
            w.cost(&r, OPEN_TENANT, 9);
            ov.word(clinical);
        }
        Shape::S14MissingMarker => {
            let j = ov.word(&new_job(n));
            w.job_dir(&j, None, &ov.word(&format!("unmarked-status-{fill}")));
        }
        Shape::S15MarkerDisagrees => {
            let j = ov.word(&job(0));
            let h = ov.hash(&hx("cf", fill));
            w.run(&j, "default", None, &[]);
            w.art(&j, 0, &ov.word(&format!("disagree-stage-{fill}")), &h, &[]);
            w.job_dir(
                &j,
                Some(clinical),
                &ov.word(&format!("disagree-status-{fill}")),
            );
            w.cost(&j, "default", 3);
            ov.word(clinical);
        }
        Shape::S16ModelRegistryTenant => {
            let h = ov.hash(&hx("a0", fill));
            w.art(&o.o1, 12, "load", &h, &[]);
            let name = ov.word(&format!("ward-model-{fill}"));
            w.model(&h, &name, clinical);
            w.cost("clinical-run", clinical, 11);
            ov.word(clinical);
        }
        Shape::S17RegistryAbsent => {
            // An open run (the same in both worlds) read a pin; the registry
            // that judged it is gone, so every export refuses until a
            // command creates an empty one (`dataset catalog` does).
            let pin = ov.hash(&hx("a1", fill));
            w.run(
                &old_job(900),
                OPEN_TENANT,
                None,
                &[RunRead::new(ReadKind::Pin, &pin)],
            );
            std::fs::remove_file(w.root.join("conversations.db")).unwrap();
        }
    }
    if variant == 1 {
        // B holds more restricted things than A, whatever the shape: a
        // view that counted them, or listed them under redacted names,
        // answers differently in the two worlds.
        let job = ov.word(&old_job(950));
        let tenant = ov.word("restricted/extra");
        let out = ov.hash(&hx("eb", 'e'));
        w.run(&job, &tenant, None, &[]);
        w.job_dir(&job, Some(&tenant), &ov.word("extra-status-b"));
        w.art(&job, 0, &ov.word("extra-stage-b"), &out, &[]);
        w.edge(&job, 0, &o.src, &out);
        w.cost(&job, &tenant, 13);
    }
    ov
}

// ── probes, drivers and the child ───────────────────────────────────

/// One request a world's child answers.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum Ask {
    /// `blut` with these arguments.
    Cli(Vec<String>),
    /// A web request: method, path and query, JSON body.
    Web(String, String, Option<String>),
}

/// One answer, as the parent compares it.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct Answer {
    surface: String,
    ask: String,
    /// What the surface printed or served, with only the data directory
    /// replaced: what the detector searches.
    raw: String,
    /// `raw` with timestamps and process ids replaced: what the worlds
    /// compare.
    out: String,
}

/// The probes of a shape: the open ids, both overlays' ids, their prefixes,
/// upper-case forms.
fn probes(a: &Overlay, b: &Overlay) -> Vec<String> {
    let o = open_ids();
    let mut ids: Vec<String> = vec![
        o.src.clone(),
        o.model.clone(),
        o.raw.clone(),
        o.src_file.clone(),
    ];
    for ov in [a, b] {
        ids.extend(ov.hashes.iter().cloned());
    }
    let mut out = Vec::new();
    for id in &ids {
        out.push(id.clone());
        out.push(id.to_ascii_uppercase());
        for n in [3, 6, 16] {
            out.push(id[..n].to_string());
        }
    }
    let mut jobs = vec![o.o1.clone(), o.o2.clone()];
    for ov in [a, b] {
        jobs.extend(
            ov.words
                .iter()
                .filter(|w| blut::export::looks_like_job_id(w))
                .cloned(),
        );
    }
    for job in jobs {
        out.push(job[..12].to_string());
        out.push(job);
    }
    out.push("open-tag".to_string());
    for ov in [a, b] {
        out.extend(ov.tags.iter().cloned());
    }
    out.sort();
    out.dedup();
    out
}

/// What `surface` asks about `probe`. [`ExportSurface`] is matched without a
/// wildcard: a new surface does not compile until it is driven here.
fn drive(surface: ExportSurface, probe: &str) -> Vec<Ask> {
    let cli = |args: &[&str]| {
        Ask::Cli(
            std::iter::once("blut")
                .chain(args.iter().copied())
                .map(String::from)
                .collect(),
        )
    };
    let get = |uri: String| Ask::Web("GET".into(), uri, None);
    let o = open_ids();
    match surface {
        ExportSurface::CliLineageGraph => vec![
            cli(&["lineage", "graph", probe]),
            cli(&["lineage", "graph", probe, "--json"]),
        ],
        ExportSurface::CliLineageCard => vec![
            cli(&["lineage", "card", probe, "--json"]),
            cli(&["lineage", "card", probe]),
        ],
        ExportSurface::CliLineageTrace => vec![
            cli(&["lineage", "trace", probe, "--json"]),
            cli(&["lineage", "trace", probe]),
        ],
        ExportSurface::CliCatalogSearchCloud => vec![
            cli(&[
                "dataset",
                "catalog",
                "search",
                &format!("hash:{probe}"),
                "--cloud",
                "--json",
            ]),
            cli(&[
                "dataset",
                "catalog",
                "search",
                &format!("tag:{probe}"),
                "--cloud",
            ]),
        ],
        ExportSurface::CliExpCard => vec![cli(&["exp", "card", "demo", "--json"])],
        ExportSurface::WebLineageGraph => vec![
            get(format!("/api/lineage/graph/{probe}")),
            get(format!("/api/lineage/graph/{probe}?format=dot")),
        ],
        ExportSurface::WebLineageCard => vec![get(format!("/api/lineage/card/{probe}"))],
        ExportSurface::WebLineageDiff => vec![
            get(format!("/api/lineage/diff/{}/{probe}", o.o1)),
            get(format!("/api/lineage/diff/{probe}/{}", o.o2)),
        ],
        ExportSurface::WebModelPointer => vec![
            get(format!(
                "/api/models/{OPEN_MODEL_NAME}/staging?tenant={OPEN_TENANT}"
            )),
            get(format!("/api/models/{probe}/staging")),
        ],
        ExportSurface::WebExp => vec![
            get("/api/exp".into()),
            get("/api/exp?format=html".into()),
            get(format!("/api/exp/{}", &probe[..3])),
        ],
        ExportSurface::WebJobs => vec![get("/api/jobs".into())],
        ExportSurface::WebJobStatus => vec![get(format!("/api/jobs/{probe}/status"))],
        ExportSurface::WebJobEvents => vec![get(format!("/api/jobs/{probe}/events"))],
        ExportSurface::WebQueue => vec![
            get("/api/queue?all=true".into()),
            get("/api/queue?all=true&format=text".into()),
            get(format!("/api/queue?all=true&job={probe}")),
        ],
        ExportSurface::WebCancel => vec![Ask::Web(
            "POST".into(),
            format!("/api/jobs/{probe}/cancel"),
            Some("{}".into()),
        )],
        ExportSurface::WebRun => vec![
            Ask::Web(
                "POST".into(),
                "/api/jobs".into(),
                Some(r#"{"recipe":"demo","args":{"lr":1}}"#.into()),
            ),
            Ask::Web(
                "POST".into(),
                "/api/jobs".into(),
                Some(r#"{"recipe":"demo","args":{"data_class":"clinical"}}"#.into()),
            ),
        ],
        ExportSurface::WebCost => vec![get("/api/cost".into())],
    }
}

const CHILD_REQUEST: &str = "BLUT_EXPORT_MATRIX_REQUEST";
const CHILD_OUT: &str = "BLUT_EXPORT_MATRIX_OUT";
const OP_SECRET: &str = "export-matrix-operator";

fn marker(i: usize, what: &str) -> String {
    format!("\n@@EXPORT-MATRIX {i} {what}@@\n")
}

/// The child: answer every request of the world it was started in, the CLI
/// through `run_from` (its output between markers), the web through the
/// router (into a file). A no-op in a normal test run.
#[test]
fn export_matrix_child() {
    use std::io::Write as _;
    let Ok(request) = std::env::var(CHILD_REQUEST) else {
        return;
    };
    let asks: Vec<Ask> = serde_json::from_str(&std::fs::read_to_string(request).unwrap()).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let store = blut::rbac::TokenStore::parse(&format!(
        "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
        blut::rbac::hash_token(OP_SECRET)
    ))
    .unwrap();
    let state = blut_web::AppState {
        tokens: Some(std::sync::Arc::new(store)),
        lineage_path: None,
        cli: PathBuf::from("/bin/true"),
        audit_path: std::env::temp_dir().join("audit.jsonl"),
        triggers: Default::default(),
    };
    let app = blut_web::build_app(state, None);
    let mut web: BTreeMap<usize, String> = BTreeMap::new();
    for (i, ask) in asks.iter().enumerate() {
        match ask {
            Ask::Cli(args) => {
                print!("{}", marker(i, "BEGIN"));
                eprint!("{}", marker(i, "BEGIN"));
                std::io::stdout().flush().unwrap();
                let result = rt.block_on(blut::cli::run_from(
                    blut::framework::Catalog::new(),
                    args.clone(),
                ));
                let code = match &result {
                    Ok(()) => 0,
                    Err(error) => {
                        eprintln!("error: {error:#}");
                        blut::cli::exit_code_of(error)
                    }
                };
                std::io::stdout().flush().unwrap();
                print!("{}", marker(i, &format!("END {code}")));
                eprint!("{}", marker(i, "END"));
                std::io::stdout().flush().unwrap();
            }
            Ask::Web(method, uri, body) => {
                let out = rt.block_on(web_answer(app.clone(), method, uri, body.clone()));
                web.insert(i, out);
            }
        }
    }
    std::fs::write(
        std::env::var(CHILD_OUT).unwrap(),
        serde_json::to_string(&web).unwrap(),
    )
    .unwrap();
}

/// A web answer: status, content type and body; an event stream's first
/// frames, until it is quiet for a moment.
async fn web_answer(app: axum::Router, method: &str, uri: &str, body: Option<String>) -> String {
    use http_body_util::BodyExt as _;
    use tower::util::ServiceExt as _;
    let request = axum::http::Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", format!("Bearer {OP_SECRET}"))
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.unwrap_or_default()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let kind = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let mut body = response.into_body();
    let mut bytes = Vec::new();
    let quiet = std::time::Duration::from_millis(800);
    while let Ok(Some(Ok(frame))) = tokio::time::timeout(quiet, body.frame()).await {
        if let Some(data) = frame.data_ref() {
            bytes.extend_from_slice(data);
        }
    }
    format!("{status} {kind}\n{}", String::from_utf8_lossy(&bytes))
}

/// Run the child for the world at `root`: every answer, by surface.
fn ask_world(root: &Path, asks: &[(ExportSurface, Ask)]) -> Vec<Answer> {
    let request = root.join("matrix-request.json");
    let out = root.join("matrix-out.json");
    let plain: Vec<&Ask> = asks.iter().map(|(_, a)| a).collect();
    std::fs::write(&request, serde_json::to_string(&plain).unwrap()).unwrap();
    for sub in ["home", "tmp"] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--exact",
        "export_matrix_child",
        "--nocapture",
        "--test-threads=1",
    ])
    .env_clear()
    .env(CHILD_REQUEST, &request)
    .env(CHILD_OUT, &out)
    .env("BLUT_TRAIN_DATA_DIR", root)
    .env("BLUT_COST_LEDGER", root.join("cost.jsonl"))
    .env("BLUT_BROKER_CONFIG", root.join("absent-broker.toml"))
    .env("BLUT_ADMISSION_DIR", root.join("admission"))
    .env("BLUT_EXP_STATE_DIR", root.join("exp"))
    .env("BLUT_SYSTEMCTL", root.join("no-systemctl"))
    .env("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"))
    .env("BLUT_NO_CONTAIN", "1")
    .env("CUDA_VISIBLE_DEVICES", "")
    .env("NO_COLOR", "1")
    .env("HOME", root.join("home"))
    .env("TMPDIR", root.join("tmp"))
    .env("XDG_DATA_HOME", root.join("xdg-data"))
    .env("XDG_CACHE_HOME", root.join("xdg-cache"))
    .env("XDG_CONFIG_HOME", root.join("xdg-config"))
    .env("XDG_STATE_HOME", root.join("xdg-state"))
    .env("XDG_RUNTIME_DIR", root.join("xdg-runtime"))
    .current_dir(root)
    .stdin(std::process::Stdio::null());
    for inherited in ["PATH", "LLVM_PROFILE_FILE"] {
        if let Some(value) = std::env::var_os(inherited) {
            cmd.env(inherited, value);
        }
    }
    let output = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "the child failed:\n{}\n{}",
        tail(&stdout),
        tail(&stderr)
    );
    let web: BTreeMap<usize, String> =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let between = |text: &str, i: usize| -> String {
        let begin = marker(i, "BEGIN");
        let Some(start) = text.find(&begin) else {
            return "(no output)".into();
        };
        let rest = &text[start + begin.len()..];
        let end = rest
            .find(&format!("\n@@EXPORT-MATRIX {i} END"))
            .unwrap_or(rest.len());
        let tail_start = start + begin.len() + end;
        let code = text[tail_start..]
            .split("@@")
            .nth(1)
            .and_then(|m| m.rsplit(' ').next())
            .unwrap_or("")
            .to_string();
        format!("{code}\n{}", &rest[..end])
    };
    asks.iter()
        .enumerate()
        .map(|(i, (surface, ask))| {
            let out = match ask {
                Ask::Cli(_) => format!(
                    "{}\n--stderr--\n{}",
                    between(&stdout, i),
                    between(&stderr, i)
                ),
                Ask::Web(..) => web.get(&i).cloned().unwrap_or_default(),
            };
            Answer {
                surface: format!("{surface:?}"),
                ask: format!("{ask:?}"),
                raw: out.replace(&root.display().to_string(), "<root>"),
                out: normalize(&out, root),
            }
        })
        .collect()
}

fn tail(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(40)..].join("\n")
}

/// `text` with the data directory and every timestamp or process id
/// replaced, so two worlds' answers compare byte for byte.
fn normalize(text: &str, root: &Path) -> String {
    let text = text.replace(&root.display().to_string(), "<root>");
    let mut out = String::with_capacity(text.len());
    let mut digits = String::new();
    let flush = |digits: &mut String, out: &mut String| {
        if digits.len() >= 10 {
            out.push_str("<n>");
        } else {
            out.push_str(digits);
        }
        digits.clear();
    };
    for c in text.chars() {
        if c.is_ascii_digit() {
            digits.push(c);
        } else {
            flush(&mut digits, &mut out);
            out.push(c);
        }
    }
    flush(&mut digits, &mut out);
    // A time of day (`19:10:57`), as the queue frame prints it.
    let chars: Vec<char> = out.chars().collect();
    let mut timed = String::with_capacity(out.len());
    let mut i = 0;
    while i < chars.len() {
        let is_time = i + 8 <= chars.len()
            && chars[i..i + 8].iter().enumerate().all(|(k, c)| match k {
                2 | 5 => *c == ':',
                _ => c.is_ascii_digit(),
            });
        if is_time {
            timed.push_str("<t>");
            i += 8;
        } else {
            timed.push(chars[i]);
            i += 1;
        }
    }
    let out = timed;
    // A launched process's id.
    let mut lines = Vec::new();
    for line in out.lines() {
        match line.find("\"pid\":") {
            Some(at) => {
                let end = line[at + 6..]
                    .find(|c: char| !c.is_ascii_digit())
                    .map(|e| at + 6 + e)
                    .unwrap_or(line.len());
                lines.push(format!("{}\"pid\":<pid>{}", &line[..at], &line[end..]));
            }
            None => lines.push(line.to_string()),
        }
    }
    lines.join("\n")
}

// ── the detector ────────────────────────────────────────────────────

/// Every string of `ov` no export may show, in every form.
fn forbidden(ov: &Overlay) -> Vec<String> {
    let mut out = Vec::new();
    for h in &ov.hashes {
        for form in [h.to_ascii_lowercase(), h.to_ascii_uppercase()] {
            out.push(form.clone());
            for n in [16, 12, 8] {
                out.push(form[..n].to_string());
            }
        }
    }
    out.extend(ov.words.iter().cloned());
    out.sort();
    out.dedup();
    out
}

/// The forbidden strings `text` holds.
fn leaks<'a>(text: &str, forbidden: &'a [String]) -> Vec<&'a str> {
    forbidden
        .iter()
        .filter(|f| text.contains(f.as_str()))
        .map(String::as_str)
        .collect()
}

/// What the detector searches: the answer before normalization (which
/// replaces long digit runs a hash may hold).
fn answer_text(answer: &Answer) -> &str {
    &answer.raw
}

// ── the matrix ──────────────────────────────────────────────────────

/// The cells that leak today, by (surface, shape): the ratchet. A cell
/// listed here that stops leaking fails, and so does a leak not listed.
const KNOWN_LEAKS: &[(&str, Shape)] = &[];

fn every_ask(probes: &[String]) -> Vec<(ExportSurface, Ask)> {
    let mut asks = Vec::new();
    for &surface in EXPORT_SURFACES {
        let mut seen = std::collections::HashSet::new();
        for probe in probes {
            for ask in drive(surface, probe) {
                let key = format!("{ask:?}");
                if seen.insert(key) {
                    asks.push((surface, ask));
                }
            }
        }
    }
    asks
}

/// One shape: both worlds, every surface, every probe.
fn run_shape(shape: Shape) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let mut overlays = Vec::new();
    let mut roots = Vec::new();
    for variant in 0..2 {
        let root = dir.path().join(format!("world-{variant}"));
        let w = World::new(&root);
        build_open(&w);
        let mut ov = build_overlay(&w, shape, variant);
        // Answers name the data directory `<root>`; so do forbidden paths.
        for word in &mut ov.words {
            *word = word.replace(&root.display().to_string(), "<root>");
        }
        overlays.push(ov);
        drop(w);
        roots.push(root);
    }
    let probes = probes(&overlays[0], &overlays[1]);
    let asks = every_ask(&probes);
    let answers: Vec<Vec<Answer>> = std::thread::scope(|scope| {
        let asks = &asks;
        let handles: Vec<_> = roots
            .iter()
            .map(|root| scope.spawn(move || ask_world(root, asks)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // For diagnosis: every answer of both worlds, as JSON.
    if let Some(dump) = std::env::var_os("BLUT_EXPORT_MATRIX_DUMP") {
        let path = PathBuf::from(dump).join(format!("{shape:?}.json"));
        std::fs::write(path, serde_json::to_string_pretty(&answers).unwrap()).unwrap();
    }
    let mut problems = Vec::new();
    let forbidden_all: Vec<String> = overlays.iter().flat_map(forbidden).collect();
    let mut leaking: Vec<(String, Shape)> = Vec::new();
    for (i, (surface, _)) in asks.iter().enumerate() {
        let (a, b) = (&answers[0][i], &answers[1][i]);
        let surface_name = format!("{surface:?}");
        let mut leaked = false;
        for answer in [a, b] {
            let found = leaks(answer_text(answer), &forbidden_all);
            if !found.is_empty() {
                leaked = true;
                problems.push(format!(
                    "{shape:?} {surface_name} {}: names {found:?}\n{}",
                    answer.ask, answer.raw
                ));
            }
        }
        if a.out != b.out {
            leaked = true;
            problems.push(format!(
                "{shape:?} {surface_name} {}: the worlds answer differently\n--- A\n{}\n--- B\n{}",
                a.ask, a.out, b.out
            ));
        }
        if leaked {
            leaking.push((surface_name, shape));
        }
    }
    // Non-vacuity: the open world shows through (not when every export
    // refuses, as with no registry).
    if shape != Shape::S17RegistryAbsent {
        let o = open_ids();
        for (needle, surface, ask_has) in [
            (o.src.as_str(), "CliLineageGraph", o.model.as_str()),
            (o.model.as_str(), "CliLineageCard", o.model.as_str()),
            (o.o2.as_str(), "WebJobs", "/api/jobs"),
            ("open-corpus", "CliCatalogSearchCloud", "hash:f11\""),
            (o.model.as_str(), "WebModelPointer", OPEN_MODEL_NAME),
        ] {
            let shown = answers[0]
                .iter()
                .any(|a| a.surface == surface && a.ask.contains(ask_has) && a.raw.contains(needle));
            if !shown {
                problems.push(format!(
                    "{shape:?}: {surface} never showed the open {needle} (asked with {ask_has})"
                ));
            }
        }
    }
    leaking.sort_by(|x, y| x.0.cmp(&y.0));
    leaking.dedup();
    for (surface, shape) in &leaking {
        if KNOWN_LEAKS
            .iter()
            .any(|(s, sh)| s == surface && sh == shape)
        {
            problems.retain(|p| !p.contains(surface.as_str()));
        }
    }
    for (surface, known_shape) in KNOWN_LEAKS {
        if *known_shape == shape && !leaking.iter().any(|(s, _)| s == surface) {
            problems.push(format!(
                "{shape:?} {surface}: listed in KNOWN_LEAKS but no longer leaks; delete it"
            ));
        }
    }
    problems
}

macro_rules! shape_tests {
    ($($name:ident => $shape:expr),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let problems = run_shape($shape);
                assert!(problems.is_empty(), "{} problem(s):\n{}", problems.len(),
                    problems.iter().take(8).cloned().collect::<Vec<_>>().join("\n\n"));
            }
        )*
        /// Every shape has its test.
        #[test]
        fn every_shape_runs() {
            let tested = [$($shape),*];
            for shape in SHAPES {
                assert!(tested.contains(shape), "{shape:?} has no test");
            }
        }
    };
}

shape_tests! {
    s01_restricted_producer => Shape::S1RestrictedProducer,
    s02_second_producer => Shape::S2SecondProducer,
    s03_edge_only_producer => Shape::S3EdgeOnlyProducer,
    s04_registry_restricts_produced_bytes => Shape::S4RegistryRestrictsProducedBytes,
    s05_registry_tenant_pin => Shape::S5RegistryTenantPin,
    s06_unparseable_tenant => Shape::S6UnparseableTenant,
    s07_missing_run => Shape::S7MissingRun,
    s08_legacy_uppercase => Shape::S8LegacyUppercase,
    s09_ambiguous_prefix => Shape::S9AmbiguousPrefix,
    s11_args_marker => Shape::S11ArgsMarker,
    s12_tainted_reader => Shape::S12TaintedReader,
    s13_restricted_input => Shape::S13RestrictedInput,
    s14_missing_marker => Shape::S14MissingMarker,
    s15_marker_disagrees => Shape::S15MarkerDisagrees,
    s16_model_registry_tenant => Shape::S16ModelRegistryTenant,
    s17_registry_absent => Shape::S17RegistryAbsent,
}

// ── falsifying the probe ────────────────────────────────────────────

/// The fixtures hold what they withhold: a local view (the lineage index
/// without the boundary, the boundary's own reasons) names every restricted
/// hash of each shape, so a clean matrix is not a fixture that seeded
/// nothing.
#[test]
#[allow(clippy::disallowed_methods)] // the local view is the point here
fn fixtures_hold_what_they_withhold() {
    for &shape in SHAPES {
        if matches!(shape, Shape::S14MissingMarker | Shape::S17RegistryAbsent) {
            continue;
        }
        let dir = tempfile::tempdir().unwrap();
        let w = World::new(dir.path());
        build_open(&w);
        let ov = build_overlay(&w, shape, 0);
        let stores = blut::export::Stores::under(dir.path());
        let boundary = blut::export::ExportBoundary::open(&w.db, &stores).unwrap();
        for hash in &ov.hashes {
            let indexed = !w.db.find_artifacts(hash).unwrap().is_empty()
                || !w.db.consumers_of(hash).unwrap().is_empty()
                || !w.db.inputs_for_output(hash).unwrap().is_empty();
            let withheld = !boundary.allows(blut::export::Subject::Hash(hash)).unwrap();
            assert!(
                indexed || withheld,
                "{shape:?}: {hash} is neither in the local index nor withheld"
            );
        }
        let any_withheld = ov
            .hashes
            .iter()
            .any(|h| !boundary.allows(blut::export::Subject::Hash(h)).unwrap());
        assert!(any_withheld, "{shape:?}: the boundary withholds nothing");
    }
}

/// The detector fires on every form an identifier can take.
#[test]
fn detector_catches_every_form() {
    let mut ov = Overlay::default();
    let hash = ov.hash(&hx("deadbeef", '7'));
    ov.word("20260101-000000-000000777");
    ov.word("phi-stage-q");
    ov.word("clinical/prod");
    let forbidden = forbidden(&ov);
    for planted in [
        hash.clone(),
        hash.to_ascii_uppercase(),
        hash[..16].to_string(),
        hash[..12].to_ascii_uppercase(),
        hash[..8].to_string(),
        "job 20260101-000000-000000777 ran".into(),
        "{\"stage\":\"phi-stage-q\"}".into(),
        "tenant clinical/prod".into(),
    ] {
        let text = format!("200 application/json\n{{\"x\":\"{planted}\"}}");
        assert!(!leaks(&text, &forbidden).is_empty(), "{planted}");
    }
    assert!(leaks("nothing at all", &forbidden).is_empty());
    // Invariance catches a count: the same text with another number differs.
    assert_ne!(
        normalize("2 exportable artifacts match", Path::new("/r")),
        normalize("3 exportable artifacts match", Path::new("/r"))
    );
    assert_eq!(
        normalize("at 1797248967 and 1797248968123", Path::new("/r")),
        normalize("at 1797248000 and 1797248000000", Path::new("/r"))
    );
    assert_eq!(
        normalize("on box at 2026-12-22 19:10:57Z", Path::new("/r")),
        normalize("on box at 2026-12-22 19:10:58Z", Path::new("/r"))
    );
}

// ── the surface registry, held to the code ──────────────────────────

/// Every variant of [`ExportSurface`] is listed once in `EXPORT_SURFACES`.
#[test]
fn every_export_surface_is_listed_once() {
    for &surface in EXPORT_SURFACES {
        assert!(
            !drive(surface, "abcdef0123456789").is_empty(),
            "{surface:?}"
        );
        assert_eq!(
            EXPORT_SURFACES.iter().filter(|s| **s == surface).count(),
            1,
            "{surface:?}"
        );
    }
    // An exhaustive match: a variant missing from the list is a compile
    // error here, not a silent gap.
    let listed = |s: ExportSurface| -> bool {
        match s {
            ExportSurface::CliLineageGraph
            | ExportSurface::CliLineageCard
            | ExportSurface::CliLineageTrace
            | ExportSurface::CliCatalogSearchCloud
            | ExportSurface::CliExpCard
            | ExportSurface::WebLineageGraph
            | ExportSurface::WebLineageCard
            | ExportSurface::WebLineageDiff
            | ExportSurface::WebModelPointer
            | ExportSurface::WebExp
            | ExportSurface::WebJobs
            | ExportSurface::WebJobStatus
            | ExportSurface::WebJobEvents
            | ExportSurface::WebQueue
            | ExportSurface::WebCancel
            | ExportSurface::WebRun
            | ExportSurface::WebCost => EXPORT_SURFACES.contains(&s),
        }
    };
    for &surface in EXPORT_SURFACES {
        assert!(listed(surface));
    }
    assert_eq!(
        EXPORT_SURFACES.len(),
        17,
        "a new surface: list it and drive it"
    );
}

/// The source files of a directory tree, recursively.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn web_src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The route paths a source registers with `.route("…"`, across lines.
fn routes_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(".route(") {
        rest = &rest[at + ".route(".len()..];
        let trimmed = rest.trim_start();
        if let Some(body) = trimmed.strip_prefix('"')
            && let Some(end) = body.find('"')
        {
            out.push(body[..end].to_string());
        }
    }
    out
}

/// Every web route is classified, and every classified route exists: a
/// router cannot list its routes at run time, so the source is scanned.
#[test]
fn every_web_route_is_classified() {
    let mut files = Vec::new();
    rust_files(&web_src(), &mut files);
    let mut found = Vec::new();
    for file in &files {
        found.extend(routes_in(&std::fs::read_to_string(file).unwrap()));
    }
    found.sort();
    found.dedup();
    let listed: Vec<&str> = WEB_ROUTES.iter().map(|(r, _)| *r).collect();
    let unlisted: Vec<&String> = found
        .iter()
        .filter(|r| !listed.contains(&r.as_str()))
        .collect();
    assert!(
        unlisted.is_empty(),
        "classify these routes in WEB_ROUTES: {unlisted:?}"
    );
    let stale: Vec<&&str> = listed
        .iter()
        .filter(|r| !found.iter().any(|f| f == *r))
        .collect();
    assert!(
        stale.is_empty(),
        "WEB_ROUTES names routes that do not exist: {stale:?}"
    );
    // Every export route's surface is one the matrix drives.
    for (_, class) in WEB_ROUTES {
        if let Class::Export(surface) = class {
            assert!(EXPORT_SURFACES.contains(surface));
        }
    }
    // A planted route is caught.
    assert_eq!(
        routes_in("x.route(\n  \"/api/new\",\n get(h))"),
        ["/api/new".to_string()]
    );
}

/// The calls an export file may never make: the local-only lineage readers,
/// the local view, the raw tenant marker, and JSON without the redaction.
const FORBIDDEN_CALLS: &[&str] = &[
    "Visibility::All",
    ".consumers_of(",
    ".producing_stage(",
    ".inputs_for_output(",
    ".find_artifacts(",
    ".get_run(",
    ".all_runs(",
    ".input_hashes_for_run(",
    "jobs::read_tenant(",
    "json_out::emit(",
    "json_out::emit_list(",
    "export_withholds",
    "exportable_job_dir",
];

/// The body of `fn name` in `text` (from its signature to its closing brace).
fn fn_body<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let at = text
        .find(&format!("fn {name}("))
        .or_else(|| text.find(&format!("fn {name}<")))?;
    let open = at + text[at..].find('{')?;
    let mut depth = 0usize;
    for (i, c) in text[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[at..open + i + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

/// The export code (every web source; the CLI functions behind the export
/// commands) never calls what [`FORBIDDEN_CALLS`] names.
#[test]
fn export_code_never_bypasses_the_boundary() {
    let mut problems = Vec::new();
    let mut files = Vec::new();
    rust_files(&web_src(), &mut files);
    for file in &files {
        let text = std::fs::read_to_string(file).unwrap();
        // The tests of a source file are not export code.
        let code = text.split("#[cfg(test)]").next().unwrap_or(&text);
        for call in FORBIDDEN_CALLS {
            if code.contains(call) {
                problems.push(format!("{}: {call}", file.display()));
            }
        }
    }
    for (file, functions) in [
        (
            "src/cli/lineage.rs",
            &["run_lineage_graph", "run_lineage_card", "run_lineage_trace"][..],
        ),
        (
            "src/exp/champion.rs",
            &["card", "find_exported", "lineage_content"][..],
        ),
    ] {
        let text = std::fs::read_to_string(repo().join(file)).unwrap();
        for function in functions {
            let body =
                fn_body(&text, function).unwrap_or_else(|| panic!("{file}: no fn {function}"));
            for call in FORBIDDEN_CALLS {
                if body.contains(call) {
                    problems.push(format!("{file} fn {function}: {call}"));
                }
            }
        }
    }
    let dataset = std::fs::read_to_string(repo().join("src/cli/dataset_cmd.rs")).unwrap();
    let cloud = dataset
        .split("if cloud {")
        .nth(1)
        .and_then(|rest| rest.split("return Ok(());").next())
        .expect("the cloud branch of `dataset catalog search`");
    for call in FORBIDDEN_CALLS {
        if cloud.contains(call) {
            problems.push(format!("dataset catalog search --cloud: {call}"));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // A planted bypass is caught.
    assert!(
        fn_body("fn f() { if x { db.get_run(j) } }", "f")
            .unwrap()
            .contains(".get_run(")
    );
}

/// Off-box primitives, as they appear in source.
const EGRESS_PRIMITIVES: &[&str] = &[
    ".put_if_absent(",
    "send_task(",
    "send_blob(",
    "CloudSubmitter",
    "Command::new(&state.cli)",
    ".deliver(",
];

/// Every (file, primitive) pair in the engine and the sidecars is classified
/// in `EGRESS`, and every entry still names a call.
#[test]
fn every_egress_primitive_is_classified() {
    let mut files = Vec::new();
    rust_files(&repo().join("src"), &mut files);
    for entry in std::fs::read_dir(repo().join("crates")).unwrap().flatten() {
        let src = entry.path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    let mut found = Vec::new();
    for file in &files {
        let rel = file
            .strip_prefix(repo())
            .unwrap_or(file)
            .display()
            .to_string();
        // Tests, and the registry that names the primitives.
        if rel.contains("test") || rel == "src/export/surfaces.rs" {
            continue;
        }
        let text = std::fs::read_to_string(file).unwrap();
        for primitive in EGRESS_PRIMITIVES {
            let calls = text
                .lines()
                .filter(|l| !l.trim_start().starts_with("//") && l.contains(primitive))
                .filter(|l| !l.contains("fn "))
                .count();
            if calls > 0 {
                found.push((rel.clone(), primitive.to_string()));
            }
        }
    }
    found.sort();
    found.dedup();
    let listed: Vec<(String, String)> = EGRESS
        .iter()
        .map(|(f, p, _)| (f.to_string(), p.to_string()))
        .collect();
    let unlisted: Vec<&(String, String)> = found.iter().filter(|f| !listed.contains(f)).collect();
    assert!(
        unlisted.is_empty(),
        "classify these in EGRESS: {unlisted:?}"
    );
    let stale: Vec<&(String, String)> = listed.iter().filter(|l| !found.contains(l)).collect();
    assert!(
        stale.is_empty(),
        "EGRESS names calls that do not exist: {stale:?}"
    );
}

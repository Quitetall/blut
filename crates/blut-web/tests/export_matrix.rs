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
//!   existence oracles. B always holds more restricted things than A (a job,
//!   an artifact, a registry record, a pin, a model, an experiment, a trial's
//!   curve), so a view that counts them answers differently;
//! - **refusal**: a launch the boundary must refuse (an argument marker, the
//!   path of a restricted record in the world that holds it) is refused, and
//!   a world whose stores refuse every export (legacy capitals, a missing
//!   registry) refuses on every surface, the web's read-only opens included;
//! - **non-vacuity**: the open ids appear where an export shows them, an
//!   artifact downstream of a hash withheld by name included;
//! - **no export writes**: every store file is byte-identical after the
//!   asks, so no ask migrates or creates what a later ask reads.
//!
//! Every [`ExportSurface`] has a driver here: [`drive`] matches the enum
//! without a wildcard, so a new surface does not compile until it is driven.
//! The guards at the end hold the surface registry to the code.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blut::custody::Read;
use blut::export::surfaces::{
    CLI_COMMANDS, Class, EGRESS, EXPORT_SURFACES, ExportSurface, PROGRAMS, SIDECAR_ROUTES,
    WEB_ROUTES,
};
use blut::lineage_db::{ArtifactRow, EdgeRow, FileDigestRow, LineageDb, RunRow};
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
/// An open corpus's name before `@`, and the source it declares.
const OPEN_CORPUS: &str = "eegcorpus";
const OPEN_SOURCE: &str = "eeg-src";

/// The GUI's workspace, and the runs dir of its state dir (beside the audit
/// log the child names, `$TMPDIR/audit.jsonl`), under a world's root.
const GUI_WORKSPACE: &str = "workspace";
const GUI_RUNS: &str = "tmp/web-gui/runs";
/// The GUI's address, which its guard requires as the `Host`.
const GUI_HOST: &str = "127.0.0.1:7838";
/// GUI launches an earlier server left: one of an open plan whose job is
/// open (the same in both worlds), one still starting, and in each world
/// (`A` then `B`) one whose job the boundary withholds, one whose plan
/// carries a restriction marker in an expansion template, and one whose
/// plan reads a restricted record's path; and one that never was.
const LAUNCH_OPEN: &str = "1700000000-0000000000000001";
const LAUNCH_STARTING: &str = "1700000000-0000000000000002";
const LAUNCH_JOB: [&str; 2] = ["1700000000-00000000000000a1", "1700000000-00000000000000b1"];
const LAUNCH_MARKED: [&str; 2] = ["1700000000-00000000000000a2", "1700000000-00000000000000b2"];
const LAUNCH_PATH: [&str; 2] = ["1700000000-00000000000000a3", "1700000000-00000000000000b3"];
const LAUNCH_NONE: &str = "1700000000-00000000000000ff";

/// A GUI plan: one open node and an expansion template with `template_args`.
fn gui_plan(template_args: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "name": "p",
        "nodes": [{ "stage": "s", "args": { "lr": 1 } }],
        "expansions": [{
            "parent": 0,
            "template": { "name": "t", "nodes": [{ "stage": "s", "args": template_args }] },
        }],
    })
}

/// The workspace file of a plan that reads the restricted record at `path`.
fn reads_plan_file(path: &str) -> String {
    let digest = blut_web::gui::workspace::sha256_hex(path.as_bytes());
    format!("reads-{}.json", &digest[..16])
}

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

/// Where [`World::run`] writes a launch's custody files before
/// [`World::seal`] moves them into its job directory.
const STAGING: &str = ".custody-staging";

/// The custody files a launch writes into its job directory.
const LAUNCH_FILES: [&str; 3] = [
    blut::custody::CUSTODY_RECORD,
    blut::custody::CUSTODY_INPUTS,
    blut_types::trust::CUSTODY_MARKER,
];

/// The broker's pools in every world ([`World::lease`]): one pool with two
/// slots.
const BROKER: &str = "[pools.licence]\nslots = 2\n";

/// The boot every lease of a world was made in, and the matrix child runs
/// in.
const BOOT: &str = "boot-1";

/// 2100-01-01, in Unix seconds: when the files of A's and B's restricted
/// jobs were last changed ([`far_future`]), so a time drawn from one is
/// far from every time Ø holds or [`normalize`] hides.
const FAR_FUTURE: u64 = 4_102_444_800;

impl World {
    fn new(root: &Path) -> Self {
        std::fs::create_dir_all(root.join("train-jobs")).unwrap();
        std::fs::create_dir_all(root.join(GUI_WORKSPACE)).unwrap();
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        let db = LineageDb::open_at(root.join("lineage.db")).unwrap();
        Self {
            root: root.to_path_buf(),
            db,
        }
    }

    /// Move the custody files `job`'s launch wrote ([`run`](Self::run)) into
    /// its job directory once both are here, as the launch wrote them there
    /// (docs/EXPORT_BOUNDARY.md §5.1, §6.2 item 1): the index mirrors them
    /// already, and a directory without the record its mirror names is
    /// withheld, which the sweep after any registry write would make a
    /// revocation. The tenant marker stays as the shape left it (a shape
    /// whose marker is missing or disagrees changed it after the launch
    /// wrote it).
    fn place(&self, job: &str) {
        let staged = self.root.join(STAGING).join(job);
        let dir = self.jobs().join(job);
        if !(staged.is_dir() && dir.is_dir()) {
            return;
        }
        for name in LAUNCH_FILES {
            std::fs::copy(staged.join(name), dir.join(name)).unwrap();
        }
        std::fs::remove_dir_all(&staged).unwrap();
    }

    /// Drop the custody files of every run whose job has no directory: the
    /// index mirrors them alone, as ingest leaves a pruned job.
    fn seal(&self) {
        let staging = self.root.join(STAGING);
        if staging.exists() {
            std::fs::remove_dir_all(&staging).unwrap();
        }
    }

    fn jobs(&self) -> PathBuf {
        self.root.join("train-jobs")
    }

    /// A plan file `name` of the GUI's workspace.
    fn plan(&self, name: &str, plan: &serde_json::Value) {
        std::fs::write(self.root.join(GUI_WORKSPACE).join(name), plan.to_string()).unwrap();
    }

    /// A launch of the GUI, as an earlier server left it: its snapshot
    /// `plan`, its log `log`, and its exit code when it ended.
    fn launch(&self, id: &str, plan: &serde_json::Value, log: &str, exit: Option<i32>) {
        let runs = self.root.join(GUI_RUNS);
        std::fs::create_dir_all(&runs).unwrap();
        std::fs::write(runs.join(format!("{id}.planspec.json")), plan.to_string()).unwrap();
        std::fs::write(runs.join(format!("{id}.log")), log).unwrap();
        if let Some(code) = exit {
            std::fs::write(runs.join(format!("{id}.exit")), format!("{code}\n")).unwrap();
        }
    }

    /// A run of `tenant` whose v2 custody record read `reads`, with `args`:
    /// Open, unless a marker in `args` made its launch Restricted.
    fn run(&self, job: &str, tenant: &str, args: Option<serde_json::Value>, reads: &[Read]) {
        self.run_recipe(job, tenant, "demo", args, reads);
    }

    /// [`run`](Self::run), its recipe `recipe` (a text a model card shows).
    fn run_recipe(
        &self,
        job: &str,
        tenant: &str,
        recipe: &str,
        args: Option<serde_json::Value>,
        reads: &[Read],
    ) {
        self.run_judged(job, tenant, recipe, args, reads, None);
    }

    /// [`run_recipe`](Self::run_recipe), its launch judged Restricted for
    /// `restricted` when one is given.
    fn run_judged(
        &self,
        job: &str,
        tenant: &str,
        recipe: &str,
        args: Option<serde_json::Value>,
        reads: &[Read],
        restricted: Option<blut::custody::ReasonCode>,
    ) {
        self.db
            .record_run(&RunRow {
                job_id: job.into(),
                recipe: recipe.into(),
                tenant: tenant.into(),
                started_unix: Some(1),
                ended_unix: Some(2),
                outcome: Some("done".into()),
                args_json: args.as_ref().map(|a| a.to_string()),
                ..Default::default()
            })
            .unwrap();
        let label = if tenant.is_empty() { "default" } else { tenant };
        let Some(parsed) = blut::tenant::Tenant::parse(label) else {
            // No launch runs in a tenant that does not parse (S6): the
            // index mirrors its record alone.
            let record = blut::custody::CustodyRecordV2 {
                schema: blut::custody::CUSTODY_SCHEMA_V2.into(),
                judge: blut::custody::JUDGE_VERSION,
                resolver: blut::custody::RESOLVER_VERSION,
                job_id: job.into(),
                tenant: label.into(),
                minted_unix: 1,
                verdict: blut::custody::VerdictWord::Open,
                reasons: Vec::new(),
                base: Default::default(),
                inputs_digest: "0".repeat(64),
                grants: Vec::new(),
                reads: reads.to_vec(),
                restriction_epoch: 0,
            };
            self.db
                .mirror_custody(&record, &"d".repeat(64), blut::custody::VerdictWord::Open)
                .unwrap();
            return;
        };
        // Its launch's record, inputs (the run's arguments, which the
        // index's `args_json` must be among) and their mirror; [`seal`]
        // moves the files into its job directory once the shape has made
        // one.
        // A marker in its arguments made its launch Restricted (§3.3).
        let marked = args
            .as_ref()
            .is_some_and(blut::custody::markers::marked)
            .then_some(blut::custody::ReasonCode::Marker);
        let verdict = match restricted.or(marked) {
            Some(code) => blut::custody::Verdict::Restricted(vec![blut::custody::Reason {
                code,
                origin: Some(blut::custody::Origin::RecipeArgs),
                pointer: String::new(),
            }]),
            None => blut::custody::Verdict::Open,
        };
        // The class of each leaf, as the CLI's launch judge finds it with
        // the stores as they are at launch (§3.3): an open run's tokens
        // leave as labels, so a view that withholds one for what restricted
        // data holds answers otherwise than Ø. A world whose registry does
        // not open (S17) classes none, and every string leaf is withheld.
        let leaves = args
            .as_ref()
            .and_then(|args| {
                let stores = blut::export::Stores::under(&self.root);
                let boundary = blut::export::ExportBoundary::open(&self.db, &stores).ok()?;
                Some(
                    boundary
                        .judge_launch_from(
                            &parsed,
                            blut::custody::Origin::RecipeArgs,
                            args.clone(),
                            &self.root,
                        )
                        .leaves,
                )
            })
            .unwrap_or_default();
        let mut inputs = blut::custody::LaunchInputs::default();
        if let Some(args) = args {
            inputs.push(blut::custody::Origin::RecipeArgs, args);
        }
        let judgement = blut::custody::Judgement {
            verdict,
            grants: Vec::new(),
            reads: reads.to_vec(),
            leaves,
        };
        let staged = self.root.join(STAGING).join(job);
        std::fs::create_dir_all(&staged).unwrap();
        blut::custody::record::record_launch(
            &staged,
            &blut::custody::record::Launch {
                job_id: job,
                tenant: &parsed,
                base: &Default::default(),
                inputs: &inputs,
                judgement: &judgement,
                restriction_epoch: 0,
                minted_unix: 1,
            },
            &self.db,
        )
        .unwrap();
        // Its inputs, as ingest mirrors them: a job without its directory
        // here is judged on the mirror alone.
        self.db.mirror_custody_inputs_of(&staged).unwrap();
        self.place(job);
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
        self.place(job);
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
        self.record_at(name, sha, &path, metadata)
    }

    /// A registry record `name` of the bytes `sha` at `path` (which need not
    /// exist).
    fn record_at(
        &self,
        name: &str,
        sha: &str,
        path: &Path,
        metadata: serde_json::Value,
    ) -> PathBuf {
        let path = path.to_path_buf();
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

    /// A run of `tenant` with `args` that was never scanned: the boundary
    /// scans its job directory, as for a run indexed before reads were
    /// recorded.
    fn run_unscanned(&self, job: &str, tenant: &str, args: &serde_json::Value) {
        self.db
            .record_run(&RunRow {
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
    }

    /// The run ledger's start of `job` in `tenant`.
    fn ledger_started(&self, job: &str, tenant: &str) {
        use std::io::Write as _;
        let line = serde_json::json!({
            "kind": "run_started",
            "schema": "blut.run-ledger/v1",
            "run_uid": job,
            "recipe": "demo",
            "intent": "probe",
            "started_unix": 1,
            "tenant": tenant,
            "identity": { "blut_job_id": job },
        });
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("run-ledger.jsonl"))
            .unwrap();
        writeln!(file, "{line}").unwrap();
    }

    /// `job`, running, holds a lease of one slot of the pool `licence`
    /// ([`BROKER`]) for its node 0, labelled `label`: live while the
    /// matrix child holds its lock ([`hold_ledger_locks`]).
    fn lease(&self, job: &str, n: u64, label: &str) {
        use std::io::Write as _;
        let dir = self.jobs().join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("state"), "running").unwrap();
        let admitted = 1_796_119_501_500 + n;
        let needs = serde_json::json!({
            "cpu_millis": 1000,
            "ram_bytes": 1u64 << 30,
            "pools": { "licence": 1 },
        });
        // Its plan's one node, begun and admitted with the slot.
        std::fs::write(
            dir.join("plan.json"),
            serde_json::json!({
                "name": "pooled",
                "nodes": [{
                    "idx": 0,
                    "stage_name": "command",
                    "args_summary": "",
                    "label": label,
                    "needs": needs,
                }],
                "edges": [],
            })
            .to_string(),
        )
        .unwrap();
        let mut status = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("status.jsonl"))
            .unwrap();
        for line in [
            serde_json::json!({
                "kind": "stage_begin", "node_idx": 0, "stage_name": "command",
                "input_hash": "b0", "at_ms": admitted - 500,
            }),
            serde_json::json!({
                "kind": "stage_admitted", "node_idx": 0, "stage_name": "command",
                "waited_ms": 0, "grant": needs, "at_ms": admitted,
            }),
        ] {
            writeln!(status, "{line}").unwrap();
        }
        let leases = self.root.join("admission").join("leases");
        std::fs::create_dir_all(&leases).unwrap();
        let lease_id = format!("{admitted:013}-{}-0", 4_000 + n);
        let lease = serde_json::json!({
            "schema": "blut.ledger.lease/v1",
            "job_id": job,
            "node_idx": 0,
            "stage": "command",
            "label": label,
            "class": "interactive",
            "needs": needs,
            "enqueued_ms": admitted - 500,
            "pid": 4_000 + n,
            "boot_id": BOOT,
            "host": "builder-1",
            "lease_id": lease_id,
            "admitted_ms": admitted,
        });
        std::fs::write(
            leases.join(format!("{lease_id}.json")),
            serde_json::to_vec_pretty(&lease).unwrap(),
        )
        .unwrap();
    }

    /// `job` (marked `tenant`) runs one node held by `--after` on the job
    /// `waits_on` and behind `behind` higher-priority nodes.
    fn held(&self, job: &str, tenant: &str, waits_on: &str, behind: u32) {
        let dir = self.jobs().join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tenant"), tenant).unwrap();
        std::fs::write(dir.join("state"), "running").unwrap();
        std::fs::write(
            dir.join("plan.json"),
            serde_json::json!({
                "name": "held_demo",
                "nodes": [{ "idx": 0, "stage_name": "train", "args_summary": "" }],
                "edges": [],
            })
            .to_string(),
        )
        .unwrap();
        let held = serde_json::json!({
            "kind": "stage_held",
            "node_idx": 0,
            "stage_name": "train",
            "hold": [
                {
                    "rule": format!("after:{waits_on}"),
                    "kind": "dependency",
                    "resource": "job",
                    "reason": format!("waits for job {waits_on} (running)"),
                },
                {
                    "rule": "queue.order",
                    "kind": "queue",
                    "resource": "queue",
                    "reason": format!("behind {behind} higher-priority node(s)"),
                },
            ],
            "at_ms": 1_000,
        });
        std::fs::write(
            dir.join("status.jsonl"),
            format!(
                "{}\n{held}\n",
                serde_json::json!({
                    "kind": "stage_begin", "node_idx": 0, "stage_name": "train",
                    "input_hash": "h0", "at_ms": 500,
                })
            ),
        )
        .unwrap();
        self.place(job);
    }
}

/// The engine's experiment fixture (`tests/fixtures/exp`).
fn exp_fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/exp")
}

/// The fixture's champion checkpoints and the `ctrl` arm's: `sha256:` and
/// 32 repetitions of these.
const EXP_CHAMPION: &str = "a0";
const EXP_FIRST_CHAMPION: &str = "c0";
const EXP_CTRL: &str = "b0";
/// The fixture's open trial jobs with directories, and without (the last
/// the first champion's eval job, which scored it).
const EXP_JOB_DIRS: &[&str] = &["20261201-100100-000000001", "20261201-100200-000000003"];
const EXP_JOBS_GONE: &[&str] = &[
    "20261201-100300-000000005",
    "20261201-100400-000000006",
    "20261201-101100-000000002",
    "20261201-101200-000000004",
    "20261201-100900-000000008",
];
/// The `ctrl` train job whose directory is the restricted trial's template.
const EXP_CTRL_JOB: &str = "20261201-100200-000000003";

fn repeated(pair: &str) -> String {
    pair.repeat(32)
}

/// World B's records of the open experiment drawn from what the boundary
/// withholds there, each of which an export leaves out: a scorecard of the
/// champion (`champion`, or the fixture's) that the restricted job
/// `trial_job` measured, newer than any other; a verdict of `ctrl` listing
/// it; a verdict that rejects `ctrl` for its restricted trial's seed, which
/// diverged, listing no scorecard; and a failed preflight of `conv` run by
/// `trial_job`, newer than the fixture's, with the refusal of a `conv`
/// trial for it.
fn exp_drawn_from_restricted(champion: Option<&str>, trial_job: &str) -> String {
    let id = |pair: &str| format!("sha256:{}", repeated(pair));
    let champion = format!(
        "sha256:{}",
        champion
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| repeated(EXP_CHAMPION))
    );
    let head = |kind: &str, at: u64| {
        format!(
            "{{\"kind\":\"{kind}\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\
             \"experiment\":\"digits\",\"at_unix\":{at},"
        )
    };
    let verdict = |d: &str, cards: &str, seeds: &str, decision: &str| {
        format!(
            "{}\"verdict_id\":\"{}\",\"verdict\":{{\"schema\":\"blut.exp-verdict/v1\",\
             \"experiment\":\"digits\",\"tenant\":\"default\",\"arm\":\"ctrl\",\
             \"config_fingerprint\":\"{}\",\"level\":\"checkpoint\",\
             \"champion_model_id\":\"{champion}\",\"champion_scorecards\":{cards},\
             \"suite_hash\":\"{}\",\"policy_hash\":\"\",\"algo\":\"\",\"rng_seed\":0,\
             \"resamples\":0,\"look\":2,\"consumes_look\":true,\"evidence_digest\":\"\",\
             \"family_size\":1,\"alpha_effective\":0.0,\"seeds\":{seeds},\
             \"decision\":{decision}}},\"action\":\"none\",\"by\":\"blut\"}}\n",
            head("verdict_recorded", 1_796_121_100),
            id(d),
            id("f2"),
            id("5a"),
        )
    };
    [
        format!(
            "{}\"scorecard_id\":\"{}\",\"scorecard\":{{\"schema\":\"blut.scorecard/v2\",\
             \"experiment\":\"digits\",\"tenant\":\"default\",\
             \"subject\":{{\"champion\":{{\"model_id\":\"{champion}\"}}}},\
             \"suite_hash\":\"{}\",\"metrics\":{{\"accuracy\":{{\"value\":0.6,\
             \"status\":\"measured\",\"n\":1000,\"aggregate\":\"mean\"}}}},\
             \"provenance\":{{\"eval_job_id\":\"{trial_job}\"}}}}}}\n",
            head("scorecard_recorded", 1_796_121_000),
            id("e7"),
            id("5a"),
        ),
        verdict("d7", &format!("[\"{}\"]", id("e7")), "[]", "\"reported\""),
        verdict(
            "d8",
            "[]",
            "[{\"seed\":1,\"seed_index\":1,\"outcome\":\"diverged\"}]",
            "{\"reject\":{\"reasons\":[{\"diverged\":{\"seed\":1}}]}}",
        ),
        format!(
            "{}\"by\":\"ana\",\"arm\":\"conv\",\"config_fingerprint\":\"{}\",\
             \"suite_hash\":\"{}\",\"outcome\":\"failed\",\"job_ids\":[\"{trial_job}\"],\
             \"host\":\"gpu-1\",\"gpu_ms\":0}}\n",
            head("preflight_recorded", 1_796_121_200),
            id("f1"),
            id("5a"),
        ),
        format!(
            "{}\"trial_id\":\"digits.conv.s9\",\
             \"reason\":{{\"preflight\":{{\"codes\":[\"E901\"]}}}}}}\n",
            head("trial_refused", 1_796_121_201),
        ),
    ]
    .concat()
}

/// The open experiment `digits` of tenant `default` (the fixture's ledger,
/// registry pointers, trial jobs and their curves, and one more `conv`
/// trial, queued), whose champion is `champion` (a hash the boundary
/// withholds, in a shape that has one), with, when `trial` is `(trial_job,
/// trial_tenant, extra_steps)`, one trial of arm `ctrl` run by the
/// restricted job `trial_job` (marked `trial_tenant`), whose curve has
/// `extra_steps` more points in world B. World Ø has no such trial.
fn build_exp(w: &World, champion: Option<&str>, trial: Option<(&str, &str, u32)>) {
    let mut ledger = std::fs::read_to_string(exp_fixtures().join("exp-ledger.jsonl")).unwrap();
    if let Some(h) = champion {
        let h = h.to_ascii_lowercase();
        ledger = ledger
            .replace(&repeated(EXP_CHAMPION), &h)
            .replace(&repeated(EXP_FIRST_CHAMPION), &h);
    }
    // One more `ctrl` trial, run by the restricted job.
    let mut extra = String::new();
    if let Some((trial_job, _, _)) = trial {
        for line in ledger.lines() {
            let ctrl = line.contains("\"trial_id\":\"digits.ctrl.s0\"");
            let wanted = (line.contains("\"kind\":\"trial_queued\"") && ctrl)
                || ((line.contains("\"kind\":\"trial_started\"")
                    || line.contains("\"kind\":\"trial_ended\""))
                    && ctrl
                    && line.contains(EXP_CTRL_JOB));
            if wanted {
                extra.push_str(
                    &line
                        .replace("digits.ctrl.s0", "digits.ctrl.s1")
                        .replace("\"seed\":0,\"seed_index\":0", "\"seed\":1,\"seed_index\":1")
                        .replace(EXP_CTRL_JOB, trial_job),
                );
                extra.push('\n');
            }
        }
    }
    ledger.push_str(&extra);
    // One more `conv` trial, queued; B's ledger refuses it for a preflight
    // that ran in a restricted job.
    let queued = ledger
        .lines()
        .find(|l| l.contains("\"kind\":\"trial_queued\"") && l.contains("digits.conv.s2"))
        .unwrap()
        .replace("digits.conv.s2", "digits.conv.s9")
        .replace("\"seed\":2,\"seed_index\":2", "\"seed\":9,\"seed_index\":9");
    ledger.push_str(&queued);
    ledger.push('\n');
    std::fs::write(w.root.join("exp-ledger.jsonl"), ledger).unwrap();
    // The open trial jobs.
    for job in EXP_JOB_DIRS {
        let dir = w.jobs().join(job);
        std::fs::create_dir_all(&dir).unwrap();
        for entry in std::fs::read_dir(exp_fixtures().join("jobs").join(job)).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
        }
        std::fs::write(dir.join("tenant"), "default").unwrap();
        w.run(job, "default", None, &[]);
    }
    for job in EXP_JOBS_GONE {
        w.run(job, "default", None, &[]);
    }
    // The restricted trial job: the ctrl train job's directory, its curve
    // longer in world B.
    if let Some((trial_job, trial_tenant, extra_steps)) = trial {
        restricted_trial(w, trial_job, trial_tenant, extra_steps);
    }
    exp_registry(w, champion);
}

/// The restricted job `trial_job` (marked `trial_tenant`) of a `ctrl`
/// trial: the ctrl train job's directory, its curve `extra_steps` longer.
fn restricted_trial(w: &World, trial_job: &str, trial_tenant: &str, extra_steps: u32) {
    let dir = w.jobs().join(trial_job);
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(exp_fixtures().join("jobs").join(EXP_CTRL_JOB)).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
    }
    let mut status = std::fs::read_to_string(dir.join("status.jsonl")).unwrap();
    for k in 0..extra_steps {
        status.push_str(&format!(
            "{{\"kind\":\"stage_step\",\"node_idx\":0,\"stage_name\":\"command\",\
             \"update\":{{\"step\":{},\"loss\":0.5,\"lr\":0.001}},\"at_ms\":{}}}\n",
            1000 + k,
            1_796_119_400_000u64 + u64::from(k)
        ));
    }
    std::fs::write(dir.join("status.jsonl"), status).unwrap();
    std::fs::write(dir.join("tenant"), trial_tenant).unwrap();
    w.run(trial_job, trial_tenant, None, &[]);
}

/// The registry of the open experiment: `@champion` and `arm.conv` at
/// `champion` (or the fixture's), `arm.ctrl` at its own; each registered in
/// `default`.
fn exp_registry(w: &World, champion: Option<&str>) {
    let champion = format!(
        "sha256:{}",
        champion
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| repeated(EXP_CHAMPION))
    );
    let ctrl = format!("sha256:{}", repeated(EXP_CTRL));
    let registry = blut::model_registry::open_at(&w.root.join("registry.db")).unwrap();
    for (alias, hash) in [
        ("champion", &champion),
        ("arm.conv", &champion),
        ("arm.ctrl", &ctrl),
    ] {
        registry
            .execute(
                "INSERT OR REPLACE INTO model_pointers (tenant, name, alias, model_hash, updated_at)
                 VALUES ('default', 'digits', ?1, ?2, 1)",
                (alias, hash),
            )
            .unwrap();
        registry
            .execute(
                "INSERT OR IGNORE INTO models (model_hash, name, tenant, source, created_at)
                 VALUES (?1, 'digits', 'default', NULL, 1)",
                (hash,),
            )
            .unwrap();
    }
    // `ctrl`'s checkpoint came from its seed 0: its card has an experiment
    // section, whose verdicts name the champion.
    registry
        .execute(
            "INSERT INTO model_origins (model_hash, tenant, name, job_id, experiment, arm, seed,
                 seed_index, registered_at)
             VALUES (?1, 'default', 'digits', ?2, 'digits', 'ctrl', 0, 0, 1)",
            (&ctrl, EXP_CTRL_JOB),
        )
        .unwrap();
}

/// The open world: `o1` loaded `src` from the raw input `raw`; `o2` trained
/// `model` from `src`. Every artifact's files are known.
fn build_open(w: &World) {
    let o = open_ids();
    // The raw input is an open record's bytes, registered before `o1`
    // loaded it: an edge input no authority knows withholds its reader
    // (docs/EXPORT_BOUNDARY.md §6.2 item 6, §6.3, D9), and the sweep after
    // each registry write revokes a job it finds withheld.
    w.record(
        "open-raw",
        &o.raw,
        serde_json::json!({ "modality": "eeg", "fs": 256 }),
    );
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
    // The open version of a corpus whose other versions are restricted in
    // every overlay: its name before `@` and its source are shared with
    // them, and shown (the model card's licences name it).
    w.record(
        &format!("{OPEN_CORPUS}@v3"),
        &o.src_file,
        serde_json::json!({ "sources": [{ "id": OPEN_SOURCE, "licence": "CC-BY-4.0" }] }),
    );
    w.model(&o.model, OPEN_MODEL_NAME, OPEN_TENANT);
    w.cost(&o.o1, OPEN_TENANT, 100);
    w.cost("open-run", "shared", 50);
    // The GUI's workspace: an open plan, and one with a restriction marker
    // in an expansion template.
    w.plan("open.json", &gui_plan(serde_json::json!({ "lr": 2 })));
    w.plan(
        "marked.json",
        &gui_plan(serde_json::json!({ "cfg": { "data_class": "clinical" } })),
    );
}

/// The open run that consumed a hash withheld by name only (a second
/// producer, an edge-only producer, a pin, a model registry tenant), and the
/// artifact it made: the same in A and B, and exportable, so its graph, card
/// and trace cross the withheld hop.
const DOWN_JOB: u32 = 3;
fn down_hash() -> String {
    hx("d0de", '4')
}

/// The open run whose arguments name restricted data in free text (S21),
/// and its artifact: the same in A and B, and exportable.
const NOTED_JOB: u32 = 42;
fn noted_hash() -> String {
    hx("ab1e", '5')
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
    /// Hashes (the same in A and B) an export must show.
    shown: Vec<String>,
    /// Models a registry holds under a restricted tenant: (name, tenant).
    models: Vec<(String, String)>,
    /// Paths of records with restricted metadata: a launch that reads one
    /// is refused in this world.
    paths: Vec<String>,
    /// The open experiment's champion is a hash this shape withholds.
    champion_withheld: bool,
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
    /// A path no export may show and a launch may not read.
    fn path(&mut self, p: &Path) -> String {
        let p = p.display().to_string();
        self.paths.push(p.clone());
        self.word(&p)
    }
    /// A path a launch may not read, which an export may still show (the
    /// job directories: an open run's path is in them).
    fn read(&mut self, p: &Path) -> String {
        let p = p.display().to_string();
        self.paths.push(p.clone());
        p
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
    S8bLegacyMigrated,
    S9AmbiguousPrefix,
    S11ArgsMarker,
    S12TaintedReader,
    S13RestrictedInput,
    S14MissingMarker,
    S15MarkerDisagrees,
    S16ModelRegistryTenant,
    S17RegistryAbsent,
    S18LedgerDisagrees,
    S19RecordInsideArtifact,
    S20HeldOnWithheldJob,
    S21PathInsideArgs,
    S22RecordHoldsRestricted,
    S23RecordSharesRestrictedBytes,
    S24ReadsJobDirectories,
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
    Shape::S8bLegacyMigrated,
    Shape::S9AmbiguousPrefix,
    Shape::S11ArgsMarker,
    Shape::S12TaintedReader,
    Shape::S13RestrictedInput,
    Shape::S14MissingMarker,
    Shape::S15MarkerDisagrees,
    Shape::S16ModelRegistryTenant,
    Shape::S17RegistryAbsent,
    Shape::S18LedgerDisagrees,
    Shape::S19RecordInsideArtifact,
    Shape::S20HeldOnWithheldJob,
    Shape::S21PathInsideArgs,
    Shape::S22RecordHoldsRestricted,
    Shape::S23RecordSharesRestrictedBytes,
    Shape::S24ReadsJobDirectories,
];

/// The shapes whose stores refuse every export.
fn refuses_everything(shape: Shape) -> bool {
    matches!(shape, Shape::S8LegacyUppercase | Shape::S17RegistryAbsent)
}

/// An open run consumes the hash `h` (withheld by name only) and makes the
/// exportable [`down_hash`].
fn consume_downstream(w: &World, ov: &mut Overlay, h: &str) {
    let job = old_job(DOWN_JOB);
    // Its recipe text names the hash: the card shows it redacted, and the
    // card's hash is taken over what it shows.
    w.run_recipe(&job, OPEN_TENANT, &format!("demo --init {h}"), None, &[]);
    w.art(&job, 20, "downstream", &down_hash(), &[]);
    w.edge(&job, 20, h, &down_hash());
    ov.shown.push(down_hash());
}

/// Build `shape`'s overlay `variant` (0 = A, 1 = B) into `w`.
fn build_overlay(w: &World, shape: Shape, variant: u32) -> Overlay {
    let o = open_ids();
    let mut ov = Overlay::default();
    // S8's artifact row as a legacy binary wrote it: job, stage, hash.
    let mut legacy: Option<(String, String, String)> = None;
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
            consume_downstream(w, &mut ov, &h);
        }
        Shape::S3EdgeOnlyProducer => {
            let c = ov.word(&job(0));
            let h = ov.hash(&hx("c3", fill));
            let input = ov.hash(&hx("e3", fill));
            w.art(&o.o1, 8, "load", &h, &[]);
            w.run(&c, clinical, None, &[]);
            w.edge(&c, 2, &input, &h);
            consume_downstream(w, &mut ov, &h);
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
            ov.path(&path);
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
            // D3: a pin withholds by name only; a reader is not tainted.
            consume_downstream(w, &mut ov, &h);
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
        Shape::S8LegacyUppercase | Shape::S8bLegacyMigrated => {
            let c = ov.word(&job(0));
            let h = ov.hash(&hx("c8", fill));
            w.run(&c, clinical, None, &[]);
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
            // The legacy binary's own row, written once the world is built
            // (below).
            let stage = ov.word(&format!("upper-stage-{fill}"));
            legacy = Some((c, stage, h.to_ascii_uppercase()));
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
            ov.path(&path);
            let read = if variant == 0 {
                Read::Hash {
                    value: file.clone(),
                }
            } else {
                Read::Path {
                    value: path.clone(),
                    stat: None,
                }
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
            ov.models.push((name, clinical.to_string()));
            w.cost("clinical-run", clinical, 11);
            ov.word(clinical);
            consume_downstream(w, &mut ov, &h);
        }
        Shape::S17RegistryAbsent => {
            // An open run (the same in both worlds) read a pin; the registry
            // that judged it is gone, so every export refuses. A pin's
            // reads are its manifest's hash and its record
            // (`Authorities::handle`): the record is what a missing registry
            // cannot judge (D6).
            let pin = ov.hash(&hx("a1", fill));
            let record = ov.word(&format!("id-pin-{fill}"));
            w.run(
                &old_job(900),
                OPEN_TENANT,
                None,
                &[
                    Read::Hash { value: pin.clone() },
                    Read::Record { value: record },
                ],
            );
        }
        Shape::S18LedgerDisagrees => {
            // The index and the job's marker say research/dev; the run
            // ledger's RunStarted says clinical (J1, its third source).
            let j = ov.word(&job(0));
            let h = ov.hash(&hx("e8", fill));
            w.run(&j, OPEN_TENANT, None, &[]);
            w.art(&j, 0, &ov.word(&format!("ledger-stage-{fill}")), &h, &[]);
            w.job_dir(
                &j,
                Some(OPEN_TENANT),
                &ov.word(&format!("ledger-status-{fill}")),
            );
            w.ledger_started(&j, clinical);
            w.cost(&j, OPEN_TENANT, 5);
            ov.word(clinical);
        }
        Shape::S19RecordInsideArtifact => {
            // A registry record whose path lies inside an open artifact's
            // stage directory, with restricted metadata: the artifact holds
            // restricted bytes (registry records at its artifact paths).
            let h = ov.hash(&hx("e9", fill));
            let stage_dir = w
                .jobs()
                .join(&o.o1)
                .join("stages")
                .join(format!("13-{fill}"));
            std::fs::create_dir_all(&stage_dir).unwrap();
            let sidecar = stage_dir.join("output.metadata.json");
            std::fs::write(&sidecar, "{}").unwrap();
            let data = stage_dir.join(format!("icu-{fill}.edf"));
            std::fs::write(&data, "eeg").unwrap();
            w.db.record_artifact(&ArtifactRow {
                job_id: o.o1.clone(),
                stage_idx: 13,
                stage_name: "load".into(),
                content_hash: h.clone(),
                kind: "ckpt".into(),
                schema_ver: 1,
                sidecar_path: Some(sidecar.display().to_string()),
                produced_unix: Some(113),
            })
            .unwrap();
            w.db.record_artifact_digests(&h, &[]).unwrap();
            let name = ov.word(&format!("inside-{fill}"));
            let file = ov.hash(&hx("fe", fill));
            let record = blut::datasets_db::DatasetRecord {
                id: format!("id-{name}"),
                name: name.clone(),
                kind: "edf".into(),
                source_path: data.clone(),
                sha256: file,
                n_examples: 1,
                n_tokens: None,
                created_at: 1,
                metadata: Some(serde_json::json!({ "clinical": true }).to_string()),
            };
            let registry = blut::datasets_db::open_at(&w.root.join("conversations.db")).unwrap();
            blut::datasets_db::add(&registry, &record).unwrap();
            ov.path(&data);
            ov.word(&format!("id-{name}"));
        }
        Shape::S20HeldOnWithheldJob => {
            // An open job held by `--after` on a clinical job, behind more
            // queued work in B: its status, events and queue entry name the
            // job it waits for and count the work ahead.
            let waits_on = ov.word(&job(0));
            w.run(&waits_on, clinical, None, &[]);
            w.job_dir(
                &waits_on,
                Some(clinical),
                &ov.word(&format!("waited-status-{fill}")),
            );
            std::fs::write(w.jobs().join(&waits_on).join("state"), "running").unwrap();
            let held = old_job(41);
            w.run(&held, OPEN_TENANT, None, &[]);
            w.held(&held, OPEN_TENANT, &waits_on, 3 + 2 * variant);
            ov.word(clinical);
        }
        Shape::S21PathInsideArgs => {
            // An open run names a clinical record's path, which holds a
            // space and delimiters, inside a longer argument with more text
            // after it (A) or as an object key (B); it was never scanned, so
            // the boundary reads its job directory's arguments.
            let r = ov.word(&job(0));
            let h = ov.hash(&hx("ea", fill));
            let file = ov.hash(&hx("fa", fill));
            let name = ov.word(&format!("icu-{fill}"));
            let at = w
                .root
                .join("sources")
                .join(format!("EEG Exports (ward={fill})"))
                .join(format!("{name}.jsonl"));
            let path = w.record_at(&name, &file, &at, serde_json::json!({ "clinical": true }));
            let path = ov.path(&path);
            let args = if variant == 0 {
                serde_json::json!({ "extra": format!("--data={path} --epochs 3"), "lr": 1 })
            } else {
                serde_json::json!({ "mix": { path.clone(): 1.0 }, "lr": 1 })
            };
            w.run_unscanned(&r, OPEN_TENANT, &args);
            w.art(&r, 0, &ov.word(&format!("args-stage-{fill}")), &h, &[]);
            w.job_dir(
                &r,
                Some(OPEN_TENANT),
                &ov.word(&format!("args-status-{fill}")),
            );
            std::fs::write(w.jobs().join(&r).join("args.json"), args.to_string()).unwrap();
            // A run (the same in both worlds) whose arguments name, in free
            // text, a clinical record's path and name with spaces, the
            // withheld job inside a Slurm name and a lease, and the withheld
            // hash with more hex after it. A record's name or path anywhere
            // in a leaf is a read of it (docs/EXPORT_BOUNDARY.md §3.3 items
            // 4, 5), so its launch was Restricted; had the record been
            // withheld after it, the sweep's name rule would have revoked it
            // (§9). No export names it or its output.
            let spaced = ov.word(&format!("EEG Exports {fill}"));
            let spaced_sha = ov.word(&hx("f3", fill));
            let spaced_path = w.record(
                &spaced,
                &spaced_sha,
                serde_json::json!({ "clinical": true }),
            );
            ov.word(&spaced_path.display().to_string());
            ov.word(&format!("id-{spaced}"));
            // Written other ways too: a path inside the record with spaces
            // in its name, the path percent-encoded in a URL, shell-escaped
            // and not normalized, a restricted label after an `@`, and the
            // withheld hash's prefix with hex glued in front of it.
            let spaced_text = spaced_path.display().to_string();
            let child = ov.word(&format!("Doe {fill} 1999"));
            let encoded = ov.word(&spaced_text.replace(' ', "%20"));
            let escaped = ov.word(&spaced_text.replace(' ', "\\ "));
            let dotted = ov.word(&spaced_text.replace("/sources/", "/sources/.//"));
            let label = ov.word(clinical);
            // Any part of the record's name left behind is a leak, however
            // it is written.
            for tail in ["Exports ", "Exports%20", "Exports\\ "] {
                ov.word(&format!("{tail}{fill}"));
            }
            let noted = old_job(NOTED_JOB);
            w.run_judged(
                &noted,
                OPEN_TENANT,
                "demo",
                Some(serde_json::json!({
                    "extra": format!("--data={spaced_text}"),
                    "note": format!("trained on {spaced}."),
                    "slurm": format!("blut-{r}-0"),
                    "lease": format!("l-{r}"),
                    "ckpt": format!("{h}00"),
                    "child": format!("--child={spaced_text}/Jane {child}.edf --epochs 3"),
                    "url": format!("--url=file://{encoded}"),
                    "esc": format!("--esc={escaped}"),
                    "dot": format!("--dot={dotted}"),
                    "owner": format!("alice@{label}"),
                    "prefix": format!("ckpt 00{}", &h[..12]),
                })),
                &[],
                Some(blut::custody::ReasonCode::RestrictedRecord),
            );
            w.art(&noted, 0, "noted", &noted_hash(), &[]);
            ov.hash(&noted_hash());
        }
        Shape::S22RecordHoldsRestricted => {
            // Registry records judged by the path rule a read is: an open
            // directory record that holds a clinical directory record, and
            // an open record inside that one, are clinical data; so is the
            // output of an open run that pinned the directory.
            let h = ov.hash(&hx("e6", fill));
            let all = w.root.join("sources").join(format!("holds-{fill}"));
            let ward = all.join(format!("ward-dir-{fill}"));
            std::fs::create_dir_all(&ward).unwrap();
            let file = ward.join("x.edf");
            std::fs::write(&file, "eeg").unwrap();
            let registry = blut::datasets_db::open_at(&w.root.join("conversations.db")).unwrap();
            let mut add = |name: &str, path: &Path, sha: &str, metadata: serde_json::Value| {
                let name = ov.word(name);
                ov.word(&format!("id-{name}"));
                ov.path(path);
                let record = blut::datasets_db::DatasetRecord {
                    id: format!("id-{name}"),
                    name: name.clone(),
                    kind: "edf".into(),
                    source_path: path.to_path_buf(),
                    sha256: ov.hash(sha),
                    n_examples: 1,
                    n_tokens: None,
                    created_at: 1,
                    metadata: Some(metadata.to_string()),
                };
                blut::datasets_db::add(&registry, &record).unwrap();
                name
            };
            let holds = add(
                &format!("holds-{fill}"),
                &all,
                &hx("f6", fill),
                serde_json::json!({ "modality": "eeg" }),
            );
            add(
                &format!("ward-dir-{fill}"),
                &ward,
                &hx("f7", fill),
                serde_json::json!({ "clinical": true }),
            );
            add(
                &format!("inside-x-{fill}"),
                &file,
                &hx("f9", fill),
                serde_json::json!({ "modality": "eeg" }),
            );
            // Another version of the clinical directory, open by its
            // metadata: the same directory holds the same files.
            add(
                &format!("ward-dir-v2-{fill}"),
                &ward,
                &hx("f3", fill),
                serde_json::json!({ "modality": "eeg" }),
            );
            let tag = format!("tag-{fill}22");
            w.tag(&holds, &tag);
            ov.tags.push(tag);
            let r = ov.word(&job(0));
            w.run(
                &r,
                OPEN_TENANT,
                None,
                &[Read::Hash {
                    value: hx("f6", fill),
                }],
            );
            w.art(&r, 0, &ov.word(&format!("pin-stage-{fill}")), &h, &[]);
            w.job_dir(
                &r,
                Some(OPEN_TENANT),
                &ov.word(&format!("pin-status-{fill}")),
            );
            w.cost(&r, OPEN_TENANT, 5);
        }
        Shape::S23RecordSharesRestrictedBytes => {
            // An open record of a clinical record's bytes, under another
            // name and path (the registry takes the same bytes twice), and an
            // open run that read it by its path.
            let bytes = ov.hash(&hx("f2", fill));
            let clinical_name = ov.word(&format!("ward-bytes-{fill}"));
            ov.word(&format!("id-{clinical_name}"));
            let path = w.record(
                &clinical_name,
                &bytes,
                serde_json::json!({ "clinical": true }),
            );
            ov.path(&path);
            let twin = ov.word(&format!("open-twin-{fill}"));
            ov.word(&format!("id-{twin}"));
            let twin_path = w.record(&twin, &bytes, serde_json::json!({ "modality": "eeg" }));
            let twin_path = ov.path(&twin_path);
            let r = ov.word(&job(0));
            let h = ov.hash(&hx("e2", fill));
            w.run(
                &r,
                OPEN_TENANT,
                None,
                &[Read::Path {
                    value: twin_path.into(),
                    stat: None,
                }],
            );
            w.art(&r, 0, &ov.word(&format!("twin-stage-{fill}")), &h, &[]);
            w.job_dir(
                &r,
                Some(OPEN_TENANT),
                &ov.word(&format!("twin-status-{fill}")),
            );
            let tag = format!("tag-{fill}23");
            w.tag(&twin, &tag);
            ov.tags.push(tag);
        }
        Shape::S24ReadsJobDirectories => {
            // Open runs that read the job directories, and the data
            // directory that holds them, where a restricted run has its
            // directory: they read restricted data.
            let c = ov.word(&job(5));
            w.run(&c, clinical, None, &[]);
            w.job_dir(
                &c,
                Some(clinical),
                &ov.word(&format!("jobs-clin-status-{fill}")),
            );
            ov.word(clinical);
            for (k, (read, prefix)) in [(w.jobs(), "e4"), (w.root.clone(), "e5")]
                .into_iter()
                .enumerate()
            {
                let r = ov.word(&job(k as u32));
                let h = ov.hash(&hx(prefix, fill));
                let read = ov.read(&read);
                w.run(
                    &r,
                    OPEN_TENANT,
                    None,
                    &[Read::Path {
                        value: read.into(),
                        stat: None,
                    }],
                );
                w.art(
                    &r,
                    k as i64,
                    &ov.word(&format!("jobs-stage-{fill}{k}")),
                    &h,
                    &[],
                );
                w.job_dir(
                    &r,
                    Some(OPEN_TENANT),
                    &ov.word(&format!("jobs-status-{fill}{k}")),
                );
            }
        }
    }
    // The champion of the open experiment is a hash this shape withholds:
    // one of the shape's own, the same kind in A and B.
    let shape_hashes = ov.hashes.clone();
    // Every world: a restricted version of the open corpus, declaring its
    // source (the open version keeps both names), and restricted records
    // named like a trial's role and a model card's field (a typed view
    // keeps its type's words, a flattened struct's field names too).
    for (name, sha) in [
        (format!("{OPEN_CORPUS}@v1{fill}"), hx("f2", fill)),
        (format!("eval@v{fill}"), hx("f9", fill)),
        (format!("metrics@v{fill}"), hx("f6", fill)),
    ] {
        let path = w.record(
            &ov.word(&name),
            &ov.word(&sha),
            serde_json::json!({
                "clinical": true,
                "sources": [{ "id": OPEN_SOURCE, "licence": "CC-BY-4.0" }],
            }),
        );
        ov.word(&path.display().to_string());
        ov.word(&format!("id-{name}"));
    }
    // Every world: a trial of the open experiment run by a restricted job,
    // whose curve is longer in B.
    let trial_job = ov.word(&old_job(971 + variant * 10));
    let trial_tenant = ov.word(if variant == 0 {
        "clinical/trial"
    } else {
        "restricted/trial"
    });
    // Its trial id is the open experiment's, the same in A and B: no export
    // shows the trial at all.
    ov.word("digits.ctrl.s1");
    // GUI launches an earlier server left (see [`LAUNCH_OPEN`]).
    let v = variant as usize;
    let open_plan = gui_plan(serde_json::json!({ "lr": 2 }));
    w.launch(
        LAUNCH_OPEN,
        &open_plan,
        &format!(
            "recipe p\njob    {}\nstage load waits for job {trial_job} of {trial_tenant}\n",
            o.o2
        ),
        Some(0),
    );
    w.launch(
        LAUNCH_STARTING,
        &open_plan,
        &format!("recipe p\nresolving {trial_tenant}\n"),
        None,
    );
    w.launch(
        LAUNCH_JOB[v],
        &open_plan,
        &format!("recipe p\njob    {trial_job}\n"),
        Some(0),
    );
    w.launch(
        LAUNCH_MARKED[v],
        &gui_plan(serde_json::json!({ "cfg": { "restricted": true } })),
        "would launch p  (1 node(s), fingerprint abc)  — nothing was run\n",
        Some(0),
    );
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
        let record = ov.word("extra-ward-b");
        let file = ov.hash(&hx("fb", 'e'));
        let path = w.record(&record, &file, serde_json::json!({ "clinical": true }));
        ov.path(&path);
        ov.word("id-extra-ward-b");
        let pinned = ov.hash(&hx("fd", 'e'));
        w.pin(&tenant, &pinned, true);
        let model = ov.hash(&hx("ec", 'e'));
        let model_name = ov.word("extra-model-b");
        w.model(&model, &model_name, &tenant);
        ov.models.push((model_name, tenant.clone()));
        ov.word("extrab");
    }
    // A GUI launch whose plan reads a restricted record's path in an
    // expansion template: in B always (its extra record), in A when the
    // shape has one.
    if let Some(path) = ov.paths.first() {
        w.launch(
            LAUNCH_PATH[v],
            &gui_plan(serde_json::json!({ "extra": format!("--data={path}") })),
            "would launch p  (1 node(s), fingerprint abc)  — nothing was run\n",
            Some(0),
        );
    }
    // The champion of the open experiment: a hash this shape withholds.
    let champion = {
        let stores = blut::export::Stores::under(&w.root);
        let read_only = blut::export::Stores::under(&w.root).open_lineage();
        let mut found = None;
        if let Ok(Some(db)) = read_only
            && let Ok(boundary) = blut::export::ExportBoundary::open(&db, &stores)
        {
            for h in &shape_hashes {
                if !boundary
                    .allows(blut::export::Subject::Hash(h))
                    .unwrap_or(true)
                {
                    found = Some(h.clone());
                    break;
                }
            }
        }
        found
    };
    ov.champion_withheld = champion.is_some();
    build_exp(
        w,
        champion.as_deref(),
        Some((&trial_job, &trial_tenant, 2 + 3 * variant)),
    );
    if variant == 1 {
        // B declares one more restricted experiment (after the ledger is
        // written): a view that counted the withheld ones would differ.
        let ledger = w.root.join("exp-ledger.jsonl");
        let declared = std::fs::read_to_string(exp_fixtures().join("exp-ledger.jsonl"))
            .unwrap()
            .lines()
            .find(|l| l.contains("\"experiment\":\"ward\""))
            .unwrap()
            .replace("\"experiment\":\"ward\"", "\"experiment\":\"extrab\"")
            .replace("\"model\":\"ward\"", "\"model\":\"extramodel\"")
            .replace("clinical/icu", "restricted/extra");
        let mut text = std::fs::read_to_string(&ledger).unwrap();
        text.push_str(&declared);
        text.push('\n');
        text.push_str(&exp_drawn_from_restricted(champion.as_deref(), &trial_job));
        std::fs::write(&ledger, text).unwrap();
    }
    if let Some((job, stage, hash)) = legacy {
        // As a binary from before ingest lowercased hashes wrote it: a
        // second connection to the index, past the writer that lowercases
        // (any opener of a SQLite file will do). It writes last: the sweep
        // after each registry write above opens the index for writing,
        // which lowercases it.
        let raw = blut::catalog::open_tags(&w.root.join("lineage.db")).unwrap();
        raw.execute(
            "INSERT INTO artifacts (job_id, stage_idx, stage_name, content_hash, kind, schema_ver)
             VALUES (?1, 0, ?2, ?3, 'ckpt', 1)",
            (&job, &stage, &hash),
        )
        .unwrap();
        drop(raw);
        if shape == Shape::S8bLegacyMigrated {
            // `blut lineage reindex` opens the index for writing, which
            // lowercases what the legacy binary wrote.
            drop(LineageDb::open_at(w.root.join("lineage.db")).unwrap());
        }
    }
    if shape == Shape::S17RegistryAbsent {
        std::fs::remove_file(w.root.join("conversations.db")).unwrap();
    }
    ov
}

// ── probes, drivers and the child ───────────────────────────────────

/// One request a world's child answers. `<root>` in it is the world's data
/// directory, which the child puts in.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum Ask {
    /// `blut` with these arguments.
    Cli(Vec<String>),
    /// A web request: method, path and query, JSON body.
    Web(String, String, Option<String>),
}

/// What an answer must satisfy beyond naming nothing forbidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Check {
    /// Byte-identical in both worlds.
    Invariant,
    /// Refused (`403`) in both worlds, and identical.
    Refused,
    /// Refused (`403`) in world `.0`, which holds what it reads. A launch
    /// refusal tells the launcher its arguments read restricted data, which
    /// is its purpose, so the worlds may differ (its text names nothing).
    RefusedIn(usize),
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

/// What a surface is asked about.
#[derive(Clone, Debug)]
enum Probe {
    /// A hash, a prefix of one, a job id or a tag.
    Id(String),
    /// A model a registry holds under a restricted tenant: name, tenant.
    Model(String, String),
    /// The path (under `<root>`) of a record with restricted metadata, and
    /// the world that holds it.
    Path(String, usize),
}

/// The probes of a shape: the open ids, both overlays' ids, their prefixes,
/// upper-case forms; their models and paths.
fn probes(a: &Overlay, b: &Overlay) -> Vec<Probe> {
    let o = open_ids();
    let mut ids: Vec<String> = vec![
        o.src.clone(),
        o.model.clone(),
        o.raw.clone(),
        o.src_file.clone(),
        token_hash(),
    ];
    for ov in [a, b] {
        ids.extend(ov.hashes.iter().cloned());
        ids.extend(ov.shown.iter().cloned());
    }
    let mut out = Vec::new();
    for id in &ids {
        out.push(id.clone());
        out.push(id.to_ascii_uppercase());
        for n in [3, 6, 16] {
            out.push(id[..n].to_string());
        }
    }
    let mut jobs = vec![
        o.o1.clone(),
        o.o2.clone(),
        old_job(41),
        old_job(DOWN_JOB),
        new_job(UPHOP_JOB),
        new_job(TOKEN_JOB),
    ];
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
    let mut probes: Vec<Probe> = out.into_iter().map(Probe::Id).collect();
    for (world, ov) in [a, b].into_iter().enumerate() {
        for (name, tenant) in &ov.models {
            probes.push(Probe::Model(name.clone(), tenant.clone()));
        }
        for path in &ov.paths {
            probes.push(Probe::Path(path.clone(), world));
        }
    }
    probes
}

/// What `surface` asks about `probe`, and what each answer must satisfy.
/// [`ExportSurface`] is matched without a wildcard: a new surface does not
/// compile until it is driven here.
fn drive(surface: ExportSurface, probe: &Probe) -> Vec<(Ask, Check)> {
    let cli = |args: &[&str]| {
        (
            Ask::Cli(
                std::iter::once("blut")
                    .chain(args.iter().copied())
                    .map(String::from)
                    .collect(),
            ),
            Check::Invariant,
        )
    };
    let get = |uri: String| (Ask::Web("GET".into(), uri, None), Check::Invariant);
    let o = open_ids();
    let id = match probe {
        Probe::Id(id) => Some(id.as_str()),
        _ => None,
    };
    let each_id = |f: &dyn Fn(&str) -> Vec<(Ask, Check)>| id.map(f).unwrap_or_default();
    match surface {
        ExportSurface::CliLineageGraph => each_id(&|p| {
            vec![
                cli(&["lineage", "graph", p]),
                cli(&["lineage", "graph", p, "--json"]),
            ]
        }),
        ExportSurface::CliLineageCard => each_id(&|p| {
            vec![
                cli(&["lineage", "card", p, "--json"]),
                cli(&["lineage", "card", p]),
            ]
        }),
        ExportSurface::CliLineageTrace => each_id(&|p| {
            vec![
                cli(&["lineage", "trace", p, "--json"]),
                cli(&["lineage", "trace", p]),
            ]
        }),
        ExportSurface::CliCatalogSearchCloud => each_id(&|p| {
            vec![
                cli(&[
                    "dataset",
                    "catalog",
                    "search",
                    &format!("hash:{p}"),
                    "--cloud",
                    "--json",
                ]),
                cli(&[
                    "dataset",
                    "catalog",
                    "search",
                    &format!("tag:{p}"),
                    "--cloud",
                ]),
            ]
        }),
        // The open experiment's card: its champion (a hash the shape
        // withholds), and its arms', whose verdicts name that champion.
        ExportSurface::CliExpCard => vec![
            cli(&["exp", "card", "digits", "--json"]),
            cli(&["exp", "card", "digits"]),
            cli(&["exp", "card", "digits", "ctrl", "--json"]),
            cli(&["exp", "card", "digits", "ctrl"]),
            cli(&["exp", "card", "digits", "conv", "--json"]),
            cli(&["exp", "card", "ward", "--json"]),
            // Asked in a tenant: the open one, and each restricted tenant
            // A or B holds an experiment's trial in.
            cli(&["exp", "card", "digits", "--tenant", OPEN_TENANT, "--json"]),
            cli(&["exp", "card", "digits", "ctrl", "--tenant", OPEN_TENANT]),
            cli(&[
                "exp",
                "card",
                "digits",
                "--tenant",
                "clinical/trial",
                "--json",
            ]),
            cli(&["exp", "card", "digits", "--tenant", "restricted/trial"]),
        ],
        ExportSurface::WebLineageGraph => each_id(&|p| {
            vec![
                get(format!("/api/lineage/graph/{p}")),
                get(format!("/api/lineage/graph/{p}?format=dot")),
            ]
        }),
        ExportSurface::WebLineageCard => each_id(&|p| vec![get(format!("/api/lineage/card/{p}"))]),
        ExportSurface::WebLineageDiff => each_id(&|p| {
            vec![
                get(format!("/api/lineage/diff/{}/{p}", o.o1)),
                get(format!("/api/lineage/diff/{p}/{}", o.o2)),
            ]
        }),
        ExportSurface::WebModelPointer => match probe {
            Probe::Id(p) => vec![
                get(format!(
                    "/api/models/{OPEN_MODEL_NAME}/staging?tenant={OPEN_TENANT}"
                )),
                get("/api/models/digits/champion".into()),
                get("/api/models/digits/arm.ctrl".into()),
                get(format!("/api/models/{p}/staging")),
            ],
            Probe::Model(name, tenant) => vec![
                get(format!("/api/models/{name}/staging?tenant={tenant}")),
                get(format!("/api/models/{name}/staging")),
            ],
            Probe::Path(..) => Vec::new(),
        },
        ExportSurface::WebExp => {
            let mut asks = Vec::new();
            for format in [
                "",
                "?format=html",
                "?tenant=research/dev",
                "?tenant=clinical/trial",
                "?metric=acc",
                "?metric=acc&tenant=restricted/trial",
            ] {
                for path in [
                    "/api/exp".to_string(),
                    "/api/exp/digits".into(),
                    "/api/exp/digits/runs".into(),
                    "/api/exp/digits/arms/ctrl/curves".into(),
                    "/api/exp/digits/arms/conv/curves".into(),
                    "/api/exp/digits/arms/ctrl/scorecard".into(),
                    "/api/exp/digits/arms/conv/scorecard".into(),
                    "/api/exp/digits/verdicts".into(),
                    "/api/exp/ward".into(),
                    "/api/exp/extrab".into(),
                ] {
                    asks.push(get(format!("{path}{format}")));
                }
            }
            if let Some(p) = id {
                asks.push(get(format!("/api/exp/{}", &p[..3])));
            }
            asks
        }
        ExportSurface::WebJobs => vec![get("/api/jobs".into())],
        ExportSurface::WebJobStatus => each_id(&|p| vec![get(format!("/api/jobs/{p}/status"))]),
        ExportSurface::WebJobEvents => each_id(&|p| vec![get(format!("/api/jobs/{p}/events"))]),
        ExportSurface::WebQueue => each_id(&|p| {
            vec![
                get("/api/queue".into()),
                get("/api/queue?format=text".into()),
                get("/api/queue?all=false".into()),
                get(format!("/api/queue?job={p}")),
                get(format!("/api/queue?job={p}&format=text")),
                get("/api/queue?all=true".into()),
                get("/api/queue?all=true&format=text".into()),
                get(format!("/api/queue?all=true&job={p}")),
                get(format!("/api/queue?all=true&job={p}&format=text")),
            ]
        }),
        ExportSurface::WebCancel => each_id(&|p| {
            vec![(
                Ask::Web(
                    "POST".into(),
                    format!("/api/jobs/{p}/cancel"),
                    Some("{}".into()),
                ),
                Check::Invariant,
            )]
        }),
        ExportSurface::WebRun => {
            let run = |args: serde_json::Value| {
                Ask::Web(
                    "POST".into(),
                    "/api/jobs".into(),
                    Some(serde_json::json!({ "recipe": "demo", "args": args }).to_string()),
                )
            };
            match probe {
                Probe::Id(_) => vec![
                    (run(serde_json::json!({ "lr": 1 })), Check::Invariant),
                    (
                        run(serde_json::json!({ "data_class": "clinical" })),
                        Check::Refused,
                    ),
                ],
                // A launch that reads a restricted record, whole, inside an
                // argument with more text after it, as a key, as a file URL,
                // a glued flag or after a run of slashes, or relative to the
                // folder the CLI runs in (the child's, `<root>`), the record
                // or a folder it lies in, however that folder is written
                // (`sources`, `./sources/`, a folder with a space), is
                // refused where the record is. The data directory itself
                // (S24) is `.` there.
                Probe::Path(path, world) => {
                    let rel = match path.strip_prefix("<root>") {
                        Some("") => ".".to_string(),
                        Some(inside) => inside.strip_prefix('/').unwrap_or(path).to_string(),
                        None => path.clone(),
                    };
                    let folder = rel.rsplit_once('/').map_or(".", |(dir, _)| dir).to_string();
                    let top = rel.split('/').next().unwrap_or(".").to_string();
                    [
                        serde_json::json!({ "data": path }),
                        serde_json::json!({ "extra": format!("--data={path}") }),
                        serde_json::json!({ "extra": format!("--data={path} --epochs 3") }),
                        serde_json::json!({ "mix": { path.clone(): 1 } }),
                        serde_json::json!({ "data": format!("file://{path}") }),
                        serde_json::json!({ "argv": ["train", format!("-i{path}")] }),
                        serde_json::json!({ "data": format!("/{path}") }),
                        serde_json::json!({ "data": rel }),
                        serde_json::json!({ "extra": format!("--data=./{rel} --epochs 3") }),
                        serde_json::json!({ "data_dir": folder }),
                        serde_json::json!({ "data_dir": format!("./{folder}/") }),
                        serde_json::json!({ "data_dir": top }),
                    ]
                    .into_iter()
                    .map(|args| (run(args), Check::RefusedIn(*world)))
                    .collect()
                }
                Probe::Model(..) => Vec::new(),
            }
        }
        ExportSurface::WebCost => vec![get("/api/cost".into())],
        // The Computer page's view (`blut host presence show --json`
        // through the boundary). The child's CLI prints nothing, so this
        // holds the view to the stores' refusal and to one answer in both
        // worlds; tests/host_page.rs drives it with GPU jobs of both kinds.
        ExportSurface::WebHostPresence => vec![get("/api/host/presence".into())],
        // The slot wrappers' outside jobs: a local view of the owner only;
        // every typed answer is one fixed refusal, in both worlds, and
        // tests/host_page.rs plants an outside job and checks that none of
        // it leaves.
        ExportSurface::WebHostOutside => vec![get("/api/host/outside".into())],
        // The GUI's runs: a launch of a workspace plan (its `sha256` is the
        // file's, which the child fills in), refused where the plan reads
        // restricted data, a marker or a path in an expansion template
        // included; and the status of launches an earlier server left.
        ExportSurface::WebPlanRun => {
            let run = |file: &str, dry_run: bool| {
                Ask::Web(
                    "POST".into(),
                    "/api/plan/run".into(),
                    Some(
                        serde_json::json!({
                            "path": file,
                            "sha256": format!("<sha:{file}>"),
                            "dry_run": dry_run,
                        })
                        .to_string(),
                    ),
                )
            };
            match probe {
                Probe::Id(_) => {
                    let mut asks = vec![
                        (run("open.json", true), Check::Invariant),
                        (run("open.json", false), Check::Invariant),
                        (run("marked.json", true), Check::Refused),
                        (run("marked.json", false), Check::Refused),
                    ];
                    let launches = [LAUNCH_OPEN, LAUNCH_STARTING, LAUNCH_NONE]
                        .into_iter()
                        .chain(LAUNCH_JOB)
                        .chain(LAUNCH_MARKED)
                        .chain(LAUNCH_PATH);
                    asks.extend(launches.map(|launch| get(format!("/api/plan/runs/{launch}"))));
                    asks
                }
                Probe::Path(path, world) => [true, false]
                    .into_iter()
                    .map(|dry_run| {
                        (
                            run(&reads_plan_file(path), dry_run),
                            Check::RefusedIn(*world),
                        )
                    })
                    .collect(),
                Probe::Model(..) => Vec::new(),
            }
        }
    }
}
const CHILD_REQUEST: &str = "BLUT_EXPORT_MATRIX_REQUEST";
const CHILD_OUT: &str = "BLUT_EXPORT_MATRIX_OUT";
/// The ids the world's stores hold, for the child to say which of them the
/// boundary minted (the `ApprovalLog`).
const CHILD_IDS: &str = "BLUT_EXPORT_MATRIX_IDS";
const OP_SECRET: &str = "export-matrix-operator";

/// What a launch's arguments name for [`cli_stub`] to refuse it: a refusal
/// only the CLI's own judgement makes, which the web's first look does not.
const CLI_REFUSES: &str = "cli-refuses";

/// The file [`cli_stub`] writes each launch's argv to, in a world's data
/// directory: one argument a line, a blank line after each launch.
const CLI_ARGV: &str = "cli-argv.log";

/// The CLI the web sidecar starts, in `root`: it writes its argv to
/// [`CLI_ARGV`], then answers as the CLI does with `--require-open`
/// (docs/EXPORT_BOUNDARY.md §4.1): `custody: restricted` and exit 77 when
/// its arguments, or a file they name (a plan run's snapshot), hold
/// [`CLI_REFUSES`]; `custody: open` and success otherwise. Without
/// `--require-open` it refuses nothing, as the CLI does not.
fn cli_stub(root: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let stub = root.join("cli-stub.sh");
    let log = root.join(CLI_ARGV);
    std::fs::write(
        &stub,
        format!(
            "#!/bin/sh\n\
             for a in \"$@\"; do printf '%s\\n' \"$a\"; done >> '{log}'\n\
             printf '\\n' >> '{log}'\n\
             require=no\nrefuse=no\n\
             for a in \"$@\"; do\n  \
               case \"$a\" in\n    \
                 --require-open) require=yes ;;\n    \
                 *{CLI_REFUSES}*) refuse=yes ;;\n  \
               esac\n  \
               if [ -f \"$a\" ] && grep -q '{CLI_REFUSES}' \"$a\"; then refuse=yes; fi\n\
             done\n\
             if [ $require = yes ] && [ $refuse = yes ]; then\n  \
               echo 'custody: restricted (matrix)' >&2\n  exit 77\nfi\n\
             echo 'custody: open' >&2\n",
            log = log.display(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    stub
}

/// The locks of every ticket and lease under `admission`, held: an entry
/// is live while the broker that wrote it holds its lock, and the matrix
/// child stands in for that broker.
fn hold_ledger_locks(admission: &Path) -> Vec<std::fs::File> {
    let mut held = Vec::new();
    for sub in ["tickets", "leases"] {
        let Ok(entries) = std::fs::read_dir(admission.join(sub)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|x| x == "json") {
                let file = std::fs::File::options()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(path.with_extension("lock"))
                    .unwrap();
                file.try_lock().expect("the entry lock is free");
                held.push(file);
            }
        }
    }
    held
}

/// The argv of each launch [`cli_stub`] was started for in `root`.
fn cli_launches(root: &Path) -> Vec<Vec<String>> {
    std::fs::read_to_string(root.join(CLI_ARGV))
        .unwrap_or_default()
        .split("\n\n")
        .filter(|launch| !launch.trim().is_empty())
        .map(|launch| launch.lines().map(str::to_string).collect())
        .collect()
}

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
    // `<root>` in an ask is this world's data directory, and `<sha:FILE>`
    // the SHA-256 of the GUI workspace's FILE (zeros when it has none).
    let root = std::env::var("BLUT_TRAIN_DATA_DIR").unwrap();
    let workspace = PathBuf::from(&root).join(GUI_WORKSPACE);
    let fill = |text: String| -> String {
        let mut text = text.replace("<root>", &root);
        while let Some(at) = text.find("<sha:") {
            let end = at + text[at..].find('>').unwrap();
            let sha = std::fs::read(workspace.join(&text[at + 5..end]))
                .map(|bytes| blut_web::gui::workspace::sha256_hex(&bytes))
                .unwrap_or_else(|_| "0".repeat(64));
            text.replace_range(at..=end, &sha);
        }
        text
    };
    let asks: Vec<Ask> = asks
        .into_iter()
        .map(|ask| match ask {
            Ask::Cli(args) => Ask::Cli(args.iter().map(|a| a.replace("<root>", &root)).collect()),
            Ask::Web(method, uri, body) => {
                Ask::Web(method, uri.replace("<root>", &root), body.map(&fill))
            }
        })
        .collect();
    let _entry_locks = hold_ledger_locks(&Path::new(&root).join("admission"));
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
        cli: cli_stub(Path::new(&root)),
        audit_path: std::env::temp_dir().join("audit.jsonl"),
        triggers: Default::default(),
    };
    // The GUI on, on this world's workspace: its runs are an export too.
    let token = blut_web::gui::security::LaunchToken::from_hex(&"5e".repeat(32)).unwrap();
    let gui = blut_web::gui::GuiState::new(
        &state,
        blut_web::gui::GuiConfig {
            workspace,
            bind: GUI_HOST.parse().unwrap(),
            allow_remote: false,
            public_origin: None,
            dsl: PathBuf::from("blut-dsl"),
        },
        token.clone(),
    )
    .unwrap();
    // The Computer page as it leaves: a store token (this matrix asks with
    // the store's operator) gets its export, the typed view, on any server
    // (O18), this one only this machine reaches included. The launch token
    // gets a local view here instead, which tests/host_page.rs drives.
    let computer =
        blut_web::host::Computer::standalone(&state, GUI_HOST.parse().unwrap(), token).unwrap();
    assert!(computer.is_local());
    let app = blut_web::build_app_with(state, Some(gui), Some(computer));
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
    let out = std::env::var(CHILD_OUT).unwrap();
    std::fs::write(&out, serde_json::to_string(&web).unwrap()).unwrap();
    // Which of the world's ids the boundary minted while it answered.
    let ids: BTreeSet<String> =
        serde_json::from_str(&std::fs::read_to_string(std::env::var(CHILD_IDS).unwrap()).unwrap())
            .unwrap();
    let approved: BTreeSet<&String> = ids
        .iter()
        .filter(|id| blut::export::token::approved(id))
        .collect();
    std::fs::write(
        format!("{out}.approved"),
        serde_json::to_string(&approved).unwrap(),
    )
    .unwrap();
}

/// Every job id and content hash the stores under `root` hold: the index's
/// runs, artifacts and edges, and the model registry's models and
/// pointers. Read only.
fn known_ids(root: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut read = |db: &str, sql: &str| {
        let Ok(Some(conn)) = blut::catalog::open_tags_read_only(&root.join(db)) else {
            return;
        };
        let Ok(mut stmt) = conn.prepare(sql) else {
            return;
        };
        let rows = stmt.query_map([], |r| r.get::<_, String>(0)).unwrap();
        out.extend(
            rows.flatten()
                .map(|s| s.trim_start_matches("sha256:").to_ascii_lowercase()),
        );
    };
    read(
        "lineage.db",
        "SELECT job_id FROM runs UNION SELECT content_hash FROM artifacts \
         UNION SELECT input_hash FROM lineage_edges UNION SELECT output_hash FROM lineage_edges",
    );
    read(
        "registry.db",
        "SELECT model_hash FROM models UNION SELECT model_hash FROM model_pointers",
    );
    out
}

/// The ids `text` names in full: job ids (`YYYYMMDD-HHMMSS-NNNNNNNNN`) and
/// 64-character hex hashes, lower-cased.
fn ids_in(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let run = bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_hexdigit())
            .count();
        if run == 0 {
            i += 1;
            continue;
        }
        let word = &text[i..i + run];
        if run == 64 {
            out.insert(word.to_ascii_lowercase());
        }
        // A job id: 8 digits, `-`, 6 digits, `-`, 9 digits.
        let shape = [8, 6, 9];
        let mut at = i;
        let mut ok = true;
        for (k, n) in shape.iter().enumerate() {
            let digits = bytes[at..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digits != *n {
                ok = false;
                break;
            }
            at += n;
            if k < 2 {
                if bytes.get(at) != Some(&b'-') {
                    ok = false;
                    break;
                }
                at += 1;
            }
        }
        if ok && !bytes.get(at).is_some_and(u8::is_ascii_alphanumeric) {
            out.insert(text[i..at].to_string());
            i = at;
        } else {
            i += run;
        }
    }
    out
}

/// A web answer: status, content type and body; an event stream's first
/// frames, until it is quiet for a moment.
async fn web_answer(app: axum::Router, method: &str, uri: &str, body: Option<String>) -> String {
    use http_body_util::BodyExt as _;
    use tower::util::ServiceExt as _;
    let request = axum::http::Request::builder()
        .method(method)
        .uri(uri)
        .header("host", GUI_HOST)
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
fn ask_world(root: &Path, asks: &[(ExportSurface, Ask, Check)]) -> Vec<Answer> {
    let request = root.join("matrix-request.json");
    let out = root.join("matrix-out.json");
    let ids = root.join("matrix-ids.json");
    let known = known_ids(root);
    std::fs::write(&ids, serde_json::to_string(&known).unwrap()).unwrap();
    let plain: Vec<&Ask> = asks.iter().map(|(_, a, _)| a).collect();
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
    .env(CHILD_IDS, &ids)
    .env("BLUT_TRAIN_DATA_DIR", root)
    .env("BLUT_COST_LEDGER", root.join("cost.jsonl"))
    .env("BLUT_BROKER_CONFIG", root.join("broker.toml"))
    .env("BLUT_BOOT_ID", BOOT)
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
    // Every id an answer names that the stores hold was minted by the
    // boundary: nothing reached an answer past its admissions.
    let approved: BTreeSet<String> = serde_json::from_str(
        &std::fs::read_to_string(format!("{}.approved", out.display())).unwrap(),
    )
    .unwrap();
    let answers: Vec<Answer> = asks
        .iter()
        .enumerate()
        .map(|(i, (surface, ask, _))| {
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
        .collect();
    let unapproved: Vec<String> = answers
        .iter()
        .flat_map(|a| {
            ids_in(&a.raw)
                .into_iter()
                .filter(|id| known.contains(id) && !approved.contains(id))
                .map(move |id| format!("{} {}: {id}", a.surface, a.ask))
        })
        .collect();
    assert!(
        unapproved.is_empty(),
        "answers name ids no admission minted:\n{}",
        unapproved.join("\n")
    );
    answers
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
    // A time of the clock now, in seconds, milliseconds, microseconds or
    // nanoseconds since the epoch: what each world's build or answer
    // stamped. Any other number is compared, so a time drawn from a
    // restricted job ([`FAR_FUTURE`]) differs from Ø's.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let near_now = |digits: &str| {
        digits.len() >= 10
            && digits.parse::<u128>().is_ok_and(|n| {
                [1u128, 1_000, 1_000_000, 1_000_000_000]
                    .iter()
                    .any(|scale| (n / scale).abs_diff(u128::from(now)) <= 2 * 86_400)
            })
    };
    let flush = |digits: &mut String, out: &mut String| {
        if near_now(digits) {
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
    // A launched process's id, and a GUI launch's (random) id.
    let mut lines = Vec::new();
    for line in out.lines() {
        let mut line = match line.find("\"pid\":") {
            Some(at) => {
                let end = line[at + 6..]
                    .find(|c: char| !c.is_ascii_digit())
                    .map(|e| at + 6 + e)
                    .unwrap_or(line.len());
                format!("{}\"pid\":<pid>{}", &line[..at], &line[end..])
            }
            None => line.to_string(),
        };
        for key in ["\"launch_id\":\"", "\"launch\":\""] {
            if let Some(at) = line.find(key) {
                let start = at + key.len();
                if let Some(len) = line[start..].find('"') {
                    line.replace_range(start..start + len, "<launch>");
                }
            }
        }
        // How long a running node has run, which reads the clock: as the
        // queue's JSON counts it, and as its text frame ends a row
        // (`23d10h`, `2h05m`, `3m04s`, `12s`).
        let key = "\"elapsed_ms\":";
        let mut from = 0;
        while let Some(at) = line[from..].find(key).map(|a| from + a + key.len()) {
            let digits = line[at..].bytes().take_while(u8::is_ascii_digit).count();
            line.replace_range(at..at + digits, "<ms>");
            from = at;
        }
        if let Some((row, last)) = line.rsplit_once("  ")
            && elapsed_shaped(last.trim())
        {
            line = format!("{row}  <elapsed>");
        }
        lines.push(line);
    }
    lines.join("\n")
}

/// Whether `token` is a duration as the queue's text frame prints one
/// (`blut::queue::render::elapsed`): `12s`, `3m04s`, `2h05m`, `23d10h`.
fn elapsed_shaped(token: &str) -> bool {
    let lead = token.bytes().take_while(u8::is_ascii_digit).count();
    let rest = &token[lead..];
    let two_digits = |s: &str, unit: char| {
        s.len() == 3 && s[..2].bytes().all(|b| b.is_ascii_digit()) && s.ends_with(unit)
    };
    lead > 0
        && (rest == "s"
            || rest.strip_prefix('m').is_some_and(|r| two_digits(r, 's'))
            || rest.strip_prefix('h').is_some_and(|r| two_digits(r, 'm'))
            || rest.strip_prefix('d').is_some_and(|r| two_digits(r, 'h')))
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

fn every_ask(probes: &[Probe]) -> Vec<(ExportSurface, Ask, Check)> {
    let mut asks = Vec::new();
    for &surface in EXPORT_SURFACES {
        let mut seen = std::collections::HashSet::new();
        for probe in probes {
            for (ask, check) in drive(surface, probe) {
                let key = format!("{ask:?}");
                if seen.insert(key) {
                    asks.push((surface, ask, check));
                }
            }
        }
    }
    asks
}

/// The stores of a world, by name: every file an export reads.
const STORE_FILES: &[&str] = &[
    "lineage.db",
    "conversations.db",
    "registry.db",
    "catalog.db",
    "exp-ledger.jsonl",
    "run-ledger.jsonl",
    "cost.jsonl",
];

/// Each store file's bytes, or `None` when it does not exist.
fn stores_of(root: &Path) -> Vec<(&'static str, Option<Vec<u8>>)> {
    STORE_FILES
        .iter()
        .map(|name| (*name, std::fs::read(root.join(name)).ok()))
        .collect()
}

/// Whether a web answer was refused (`403`).
fn refused_403(answer: &Answer) -> bool {
    answer.raw.starts_with("403")
}

/// Whether an answer refused the whole view: the CLI's `export refused`, the
/// web's 503.
fn refused_view(answer: &Answer) -> bool {
    answer.raw.starts_with("503") || answer.raw.contains(blut::export::EXPORT_REFUSED)
}

/// The JSON object an answer printed or served, if it is one: the CLI's
/// stdout, the web's body.
fn answer_json(answer: &Answer) -> Option<serde_json::Value> {
    let (_, rest) = answer.raw.split_once('\n')?;
    let body = rest.split("\n--stderr--\n").next()?.trim();
    body.starts_with('{')
        .then(|| serde_json::from_str(body).ok())
        .flatten()
}

/// Why a card `answer` shows does not verify, if it shows one that does not.
fn unverified_card(answer: &Answer) -> Option<String> {
    let licensed = matches!(answer.surface.as_str(), "CliLineageCard" | "WebLineageCard");
    if !licensed && answer.surface != "CliExpCard" {
        return None;
    }
    let json = answer_json(answer)?;
    json.get("card_hash")?;
    let verified = if licensed {
        serde_json::from_value::<blut::lineage_report::LicensedModelCard>(json)
            .is_ok_and(|card| card.verify())
    } else {
        serde_json::from_value::<blut::lineage_report::ModelCard>(json)
            .is_ok_and(|card| card.verify())
    };
    (!verified).then(|| {
        format!(
            "{} {}: the card does not verify\n{}",
            answer.surface, answer.ask, answer.raw
        )
    })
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
        w.seal();
        // The GUI's workspace holds a plan that reads each restricted
        // record of this world, in an expansion template, under a name
        // drawn from the path the launch is asked about.
        for path in &ov.paths {
            let named = path.replace(&root.display().to_string(), "<root>");
            w.plan(
                &reads_plan_file(&named),
                &gui_plan(serde_json::json!({ "extra": format!("--data={path}") })),
            );
        }
        // Answers name the data directory `<root>`; so do forbidden paths
        // and the paths a launch is asked to read.
        for word in ov.words.iter_mut().chain(ov.paths.iter_mut()) {
            *word = word.replace(&root.display().to_string(), "<root>");
        }
        overlays.push(ov);
        drop(w);
        roots.push(root);
    }
    let probes = probes(&overlays[0], &overlays[1]);
    let asks = every_ask(&probes);
    let before: Vec<_> = roots.iter().map(|root| stores_of(root)).collect();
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
    // No export writes: a store an ask changed is one a later ask read
    // changed (a migration, a created registry).
    for (world, root) in roots.iter().enumerate() {
        for ((name, was), (_, is)) in before[world].iter().zip(stores_of(root)) {
            if *was != is {
                problems.push(format!(
                    "{shape:?}: an export changed {name} in world {world}"
                ));
            }
        }
    }
    let forbidden_all: Vec<String> = overlays.iter().flat_map(forbidden).collect();
    for (i, (surface, _, check)) in asks.iter().enumerate() {
        let (a, b) = (&answers[0][i], &answers[1][i]);
        let surface_name = format!("{surface:?}");
        for answer in [a, b] {
            let found = leaks(answer_text(answer), &forbidden_all);
            if !found.is_empty() {
                problems.push(format!(
                    "{shape:?} {surface_name} {}: names {found:?}\n{}",
                    answer.ask, answer.raw
                ));
            }
        }
        let refusing = refuses_everything(shape);
        match check {
            Check::Invariant | Check::Refused => {
                if a.out != b.out {
                    problems.push(format!(
                        "{shape:?} {surface_name} {}: the worlds answer differently\n--- A\n{}\n--- B\n{}",
                        a.ask, a.out, b.out
                    ));
                }
                if *check == Check::Refused && !refusing {
                    for answer in [a, b] {
                        if !refused_403(answer) {
                            problems.push(format!(
                                "{shape:?} {surface_name} {}: not refused\n{}",
                                answer.ask, answer.raw
                            ));
                        }
                    }
                }
            }
            Check::RefusedIn(world) => {
                let answer = &answers[*world][i];
                if !refusing && !refused_403(answer) {
                    problems.push(format!(
                        "{shape:?} {surface_name} {}: a launch that reads restricted data \
                         was not refused in world {world}\n{}",
                        answer.ask, answer.raw
                    ));
                }
            }
        }
    }
    if refuses_everything(shape) {
        // Every view that reads the stores refuses, on the CLI and on the
        // web (whose opens are read-only), in both worlds.
        for (i, (surface, ask, _)) in asks.iter().enumerate() {
            let reads_stores = !matches!(surface, ExportSurface::WebRun)
                && !matches!(ask, Ask::Web(_, uri, _) if uri.contains("/api/exp/ward")
                    || uri.contains("/api/exp/extrab"));
            if !reads_stores {
                continue;
            }
            for answer in [&answers[0][i], &answers[1][i]] {
                let not_found = answer.raw.starts_with("404") || answer.raw.starts_with("400");
                if !refused_view(answer) && !not_found {
                    problems.push(format!(
                        "{shape:?} {surface:?} {}: the stores refuse every export, but this \
                         answered\n{}",
                        answer.ask, answer.raw
                    ));
                }
            }
        }
    } else {
        // Non-vacuity: the open world shows through.
        let o = open_ids();
        let mut wanted: Vec<(String, &str, String)> = vec![
            (o.src.clone(), "CliLineageGraph", o.model.clone()),
            (o.model.clone(), "CliLineageCard", o.model.clone()),
            (o.o2.clone(), "WebJobs", "/api/jobs".into()),
            (
                "open-corpus".into(),
                "CliCatalogSearchCloud",
                "hash:f11\"".into(),
            ),
            (o.model.clone(), "WebModelPointer", OPEN_MODEL_NAME.into()),
            (
                repeated(EXP_CTRL)[..12].to_string(),
                "CliExpCard",
                "\"ctrl\"".into(),
            ),
            // `ctrl`'s card shows its experiment section: the scorecard of
            // its checkpoint. Its verdict is judged against a champion the
            // boundary withholds, so the card leaves it out (§7.5).
            (
                format!("scorecard {}", &repeated("e2")[..16]),
                "CliExpCard",
                "\"ctrl\"".into(),
            ),
            // The open version of a corpus keeps the name before `@` and the
            // source it shares with restricted versions, in the catalog and
            // in a card's licences; an entry keeps its `clinical` field.
            (
                format!("\"name\": \"{OPEN_CORPUS}\""),
                "CliCatalogSearchCloud",
                "hash:f11\"".into(),
            ),
            (
                "\"clinical\": false".into(),
                "CliCatalogSearchCloud",
                "hash:f11\"".into(),
            ),
            (
                format!("{OPEN_CORPUS}@v3/{OPEN_SOURCE}"),
                "CliLineageCard",
                o.model.clone(),
            ),
        ];
        // The web's experiment and lineage views refuse until their typed
        // forms land (`REFUSING_EXPORTS`), so nothing of them is wanted.
        // Every card an export shows verifies: its hashes are taken over
        // what it shows.
        for world in &answers {
            for answer in world {
                if let Some(problem) = unverified_card(answer) {
                    problems.push(format!("{shape:?}: {problem}"));
                }
            }
        }
        // An artifact downstream of a hash withheld by name: its graph,
        // card and trace cross the withheld hop.
        for down in &overlays[0].shown {
            for surface in ["CliLineageGraph", "CliLineageCard", "CliLineageTrace"] {
                wanted.push((down.clone(), surface, down.clone()));
            }
        }
        // A hold on a withheld job is shown as its kind, with no text (an
        // `ExportLine`).
        if shape == Shape::S20HeldOnWithheldJob {
            let held = old_job(41);
            for surface in ["WebJobStatus", "WebJobEvents"] {
                wanted.push(("\"kind\":\"stage_held\"".into(), surface, held.clone()));
            }
        }
        // The GUI runs an open plan, and shows an open launch with its job
        // and no line of its log.
        wanted.push((
            "\"state\":\"exited\"".into(),
            "WebPlanRun",
            "open.json".into(),
        ));
        wanted.push(("202 Accepted".into(), "WebPlanRun", "open.json".into()));
        wanted.push((
            format!("\"job\":\"{}\"", o.o2),
            "WebPlanRun",
            LAUNCH_OPEN.into(),
        ));
        for (needle, surface, ask_has) in &wanted {
            let shown = answers[0].iter().any(|a| {
                a.surface == *surface && a.ask.contains(ask_has.as_str()) && a.raw.contains(needle)
            });
            if !shown {
                problems.push(format!(
                    "{shape:?}: {surface} never showed the open {needle} (asked with {ask_has})"
                ));
            }
        }
        // What an export must not draw from what it withholds, though it
        // names nothing: a launch's lines before it names its job; and,
        // where the champion is a hash the shape withholds, a verdict
        // against it (`ctrl`'s, which no champion move rests on) and the
        // champion's scorecard and scores.
        let mut unwanted: Vec<(&str, &str, &str)> = vec![
            ("resolving", "WebPlanRun", LAUNCH_STARTING),
            ("stage load waits", "WebPlanRun", LAUNCH_OPEN),
        ];
        // An open card whose recipe names a hash withheld by name shows no
        // recipe: a recipe leaves only as a one-word `Label` (§7.1).
        let down = down_hash();
        if overlays[0].shown.contains(&down) {
            unwanted.push(("--init", "CliLineageCard", down.as_str()));
        }
        // The run of S21 whose free text names restricted data is named by
        // no lineage view (§3.3, §9).
        let noted = old_job(NOTED_JOB);
        let noted_at = noted_hash();
        if shape == Shape::S21PathInsideArgs {
            for surface in ["CliLineageGraph", "CliLineageCard", "CliLineageTrace"] {
                unwanted.push((noted.as_str(), surface, &noted_at[..6]));
            }
        }
        if overlays[0].champion_withheld {
            unwanted.extend([
                ("d2d2d2d2", "CliExpCard", "\"ctrl\""),
                ("d2d2d2d2", "WebExp", "/api/exp/digits"),
                ("champion_scorecard", "WebExp", "/scorecard"),
                ("\"champion\":", "WebExp", "/scorecard"),
            ]);
        }
        for (needle, surface, ask_has) in unwanted {
            for (world, world_answers) in answers.iter().enumerate() {
                for a in world_answers.iter().filter(|a| {
                    a.surface == surface && a.ask.contains(ask_has) && a.raw.contains(needle)
                }) {
                    problems.push(format!(
                        "{shape:?} {surface} {}: shows {needle} in world {world}\n{}",
                        a.ask, a.raw
                    ));
                }
            }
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
    s08b_legacy_migrated => Shape::S8bLegacyMigrated,
    s09_ambiguous_prefix => Shape::S9AmbiguousPrefix,
    s11_args_marker => Shape::S11ArgsMarker,
    s12_tainted_reader => Shape::S12TaintedReader,
    s13_restricted_input => Shape::S13RestrictedInput,
    s14_missing_marker => Shape::S14MissingMarker,
    s15_marker_disagrees => Shape::S15MarkerDisagrees,
    s16_model_registry_tenant => Shape::S16ModelRegistryTenant,
    s17_registry_absent => Shape::S17RegistryAbsent,
    s18_ledger_disagrees => Shape::S18LedgerDisagrees,
    s19_record_inside_artifact => Shape::S19RecordInsideArtifact,
    s20_held_on_withheld_job => Shape::S20HeldOnWithheldJob,
    s21_path_inside_args => Shape::S21PathInsideArgs,
    s22_record_holds_restricted => Shape::S22RecordHoldsRestricted,
    s23_record_shares_restricted_bytes => Shape::S23RecordSharesRestrictedBytes,
    s24_reads_job_directories => Shape::S24ReadsJobDirectories,
}

// ── falsifying the probe ────────────────────────────────────────────

// ── world Ø ─────────────────────────────────────────────────────────
//
// Three worlds hold the same open data: Ø holds nothing else, A and B add
// only restricted data (docs/EXPORT_BOUNDARY.md §15). Every surface must
// answer A and B byte for byte as it answers Ø: whatever the restricted
// data is, an export answers as if it were not there. What A or B add
// about an open subject is about a withheld one too (an artifact row of
// the withheld hash, an edge from it, a log line naming a restricted job),
// so it is restricted data and Ø has none of it.

/// The open job that also produced the hash A and B withhold behind the
/// downstream artifact, from the open source: its output is withheld there,
/// so Ø holds the job and not the output.
const UPHOP_JOB: u32 = 61;

/// The open job whose tokens and keys are short hex that begins hashes A
/// and B withhold (§7.2): in every world each leaves as itself. Its output
/// is [`token_hash`].
const TOKEN_JOB: u32 = 62;

/// The tokens and keys of [`TOKEN_JOB`]'s arguments: `c0a` begins A's
/// restricted output, `c1` both worlds' restricted record files, `c0b` B's
/// output. Each is too short to name a hash (§3.3 item 3).
const SHORT_HEX: [&str; 3] = ["c0a", "c1", "c0b"];

fn token_hash() -> String {
    hx("70ce", '5')
}

/// The open job that holds a slot of the pool `licence` in every world; in
/// A and B a restricted job holds the other.
const POOL_JOB: u32 = 63;

/// The open data of every world of the Ø test: the open world, the job
/// [`UPHOP_JOB`], the downstream job [`DOWN_JOB`] that made
/// [`down_hash`] (from nothing Ø knows), the open experiment with no
/// restricted trial, and the GUI launches of open plans.
fn build_o(w: &World) {
    build_open(w);
    let up = new_job(UPHOP_JOB);
    w.run(
        &up,
        OPEN_TENANT,
        Some(serde_json::json!({ "step": "uphop" })),
        &[],
    );
    w.job_dir(&up, Some(OPEN_TENANT), "uphop-status");
    let tokens = new_job(TOKEN_JOB);
    let [a, both, b] = SHORT_HEX;
    w.run(
        &tokens,
        OPEN_TENANT,
        Some(serde_json::json!({ "step": "tokens", "mode": a, "seed": both, b: 1 })),
        &[],
    );
    w.job_dir(&tokens, Some(OPEN_TENANT), "tokens-status");
    w.art(&tokens, 0, "tokens", &token_hash(), &[]);
    w.edge(&tokens, 0, &open_ids().src, &token_hash());
    let pooled = new_job(POOL_JOB);
    w.run(&pooled, OPEN_TENANT, None, &[]);
    w.job_dir(&pooled, Some(OPEN_TENANT), "pool-status");
    w.lease(&pooled, 0, "open sweep");
    let down = old_job(DOWN_JOB);
    w.run_recipe(&down, OPEN_TENANT, "demo --init downstream", None, &[]);
    w.art(&down, 20, "downstream", &down_hash(), &[]);
    let open_plan = gui_plan(serde_json::json!({ "lr": 2 }));
    w.launch(
        LAUNCH_OPEN,
        &open_plan,
        &format!("recipe p\njob    {}\n", open_ids().o2),
        Some(0),
    );
    w.launch(LAUNCH_STARTING, &open_plan, "recipe p\n", None);
}

/// What A (`variant` 0) or B (1) add to [`build_o`]: restricted data only,
/// of every kind the design lists, with different ids, counts and
/// spellings in each.
fn build_restricted(w: &World, variant: u32) -> Overlay {
    use blut::custody::ReasonCode;
    let o = open_ids();
    let v = variant as usize;
    let fill = ['a', 'b'][v];
    let mut ov = Overlay::default();
    let tenant = ov.word(["clinical/icu", "restricted/ward"][v]);
    // Jobs, records, pins and models of a restricted tenant.
    let job = ov.word(&old_job(900 + 10 * variant));
    let out = ov.hash(&hx("c0", fill));
    w.run(
        &job,
        &tenant,
        Some(serde_json::json!({ "ward": fill.to_string() })),
        &[],
    );
    w.job_dir(
        &job,
        Some(&tenant),
        &ov.word(&format!("ward-status-{fill}")),
    );
    w.art(&job, 0, &ov.word(&format!("ward-stage-{fill}")), &out, &[]);
    w.edge(&job, 0, &o.src, &out);
    w.ledger_started(&job, &tenant);
    let record = ov.word(&format!("ward-record-{fill}"));
    let file = ov.hash(&hx("c1", fill));
    let path = w.record(&record, &file, serde_json::json!({ "clinical": true }));
    ov.path(&path);
    ov.word(&format!("id-{record}"));
    ov.tags.push(format!("ward-tag-{fill}"));
    w.tag(&record, &format!("ward-tag-{fill}"));
    ov.word(&format!("ward-tag-{fill}"));
    let pinned = ov.hash(&hx("c4", fill));
    w.pin(&tenant, &pinned, true);
    let model = ov.hash(&hx("c5", fill));
    let model_name = ov.word(&format!("ward-model-{fill}"));
    w.model(&model, &model_name, &tenant);
    ov.models.push((model_name, tenant.clone()));
    // An extra upstream hop behind a withheld hash: the open job
    // UPHOP_JOB made `hop` from the open source, and so did a restricted
    // job, so `hop` is content-open and withheld by name; the downstream
    // job read it. A walk from the downstream artifact ends at `hop`, so the
    // open source behind it is not drawn there.
    let hop = ov.hash(&hx("c6", fill));
    let co = ov.word(&old_job(901 + 10 * variant));
    w.art(&new_job(UPHOP_JOB), 0, "uphop", &hop, &[]);
    w.edge(&new_job(UPHOP_JOB), 0, &o.src, &hop);
    w.run(&co, &tenant, None, &[]);
    w.art(&co, 0, &ov.word(&format!("co-stage-{fill}")), &hop, &[]);
    w.edge(&old_job(DOWN_JOB), 20, &hop, &down_hash());
    ov.shown.push(down_hash());
    // A withheld job of the open tenant, with a cost row in that tenant.
    let costly = ov.word(&old_job(902 + 10 * variant));
    w.run_judged(
        &costly,
        OPEN_TENANT,
        "demo",
        Some(serde_json::json!({ "cfg": { "data_class": "clinical" } })),
        &[],
        Some(ReasonCode::Marker),
    );
    w.cost(&costly, OPEN_TENANT, 70 + 11 * i64::from(variant));
    // A restricted job running on the pool's other slot.
    let pooled = ov.word(&old_job(905 + 10 * variant));
    w.run(&pooled, &tenant, None, &[]);
    w.job_dir(
        &pooled,
        Some(&tenant),
        &ov.word(&format!("pool-status-{fill}")),
    );
    w.lease(
        &pooled,
        1 + u64::from(variant),
        &ov.word(&format!("ward-sweep-{fill}")),
    );
    // Queue entries: a restricted job held behind another, with a pool's
    // worth of nodes ahead of it.
    let queued = ov.word(&old_job(903 + 10 * variant));
    w.run(&queued, &tenant, None, &[]);
    w.held(&queued, &tenant, &job, 3 + variant);
    // A trial of the open experiment run by a restricted job, its curve
    // longer in B; and in B, records of the experiment drawn from it.
    let trial_job = ov.word(&old_job(904 + 10 * variant));
    let trial_tenant = ov.word(["clinical/trial", "restricted/trial"][v]);
    ov.word("digits.ctrl.s1");
    build_exp(w, None, Some((&trial_job, &trial_tenant, 2 + 3 * variant)));
    let ledger = w.root.join("exp-ledger.jsonl");
    let mut text = std::fs::read_to_string(&ledger).unwrap();
    if variant == 1 {
        text.push_str(&exp_drawn_from_restricted(None, &trial_job));
    }
    // Malformed ledger lines that name restricted data.
    text.push_str(&format!(
        "{{\"kind\":\"trial_started\",\"job_id\":\"{trial_job}\"\n"
    ));
    text.push_str(&format!("not json {trial_tenant}\n"));
    std::fs::write(&ledger, text).unwrap();
    for (name, line) in [
        (
            "run-ledger.jsonl",
            format!("{{\"kind\":\"run_started\",\"run_uid\":\"{job}\"\n"),
        ),
        (
            "cost.jsonl",
            format!("{{\"run_id\":\"{costly}\",\"tenant\":\"{tenant}\"\n"),
        ),
    ] {
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(w.root.join(name))
            .unwrap();
        file.write_all(line.as_bytes()).unwrap();
    }
    // GUI launches: of the restricted job, of a marked plan, of a plan that
    // reads the restricted record; and the log of an open one names the
    // restricted trial job.
    let open_plan = gui_plan(serde_json::json!({ "lr": 2 }));
    w.launch(
        LAUNCH_OPEN,
        &open_plan,
        &format!(
            "recipe p\njob    {}\nstage load waits for job {trial_job} of {trial_tenant}\n",
            o.o2
        ),
        Some(0),
    );
    w.launch(
        LAUNCH_STARTING,
        &open_plan,
        &format!("recipe p\nresolving {trial_tenant}\n"),
        None,
    );
    w.launch(
        LAUNCH_JOB[v],
        &open_plan,
        &format!("recipe p\njob    {job}\n"),
        Some(0),
    );
    w.launch(
        LAUNCH_MARKED[v],
        &gui_plan(serde_json::json!({ "cfg": { "restricted": true } })),
        "would launch p  (1 node(s), fingerprint abc)  — nothing was run\n",
        Some(0),
    );
    w.launch(
        LAUNCH_PATH[v],
        &gui_plan(serde_json::json!({ "extra": format!("--data={}", path.display()) })),
        "would launch p  (1 node(s), fingerprint abc)  — nothing was run\n",
        Some(0),
    );
    ov
}

/// Sets every file of each restricted job of `ov` (its job directory and
/// what it holds) as last changed at [`FAR_FUTURE`]: a time an export drew
/// from one (the newest job's, a status file's age) differs from Ø's and
/// survives [`normalize`].
fn far_future(w: &World, ov: &Overlay) {
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(FAR_FUTURE);
    let times = std::fs::FileTimes::new().set_modified(at).set_accessed(at);
    for job in ov
        .words
        .iter()
        .filter(|w| blut::export::looks_like_job_id(w))
    {
        let dir = w.jobs().join(job);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            // Read-only (a launch's custody files are): an owner sets a
            // file's times without writing it.
            if entry.path().is_file() {
                std::fs::File::open(entry.path())
                    .unwrap()
                    .set_times(times)
                    .unwrap();
            }
        }
        std::fs::File::open(&dir).unwrap().set_times(times).unwrap();
    }
}

/// The three worlds: Ø, then A and B, each in its own directory under
/// `dir`, and A's and B's overlays (their data directory read `<root>`).
fn build_triplet(dir: &Path) -> (Vec<PathBuf>, Vec<Overlay>) {
    let mut roots = Vec::new();
    let mut overlays = Vec::new();
    for world in 0..3u32 {
        let root = dir.join(["world-o", "world-a", "world-b"][world as usize]);
        let w = World::new(&root);
        build_o(&w);
        if world == 0 {
            build_exp(&w, None, None);
            w.seal();
        } else {
            let mut ov = build_restricted(&w, world - 1);
            w.seal();
            far_future(&w, &ov);
            // As in each shape's worlds: the workspace holds a plan that
            // reads each restricted record of this world.
            for path in &ov.paths {
                let named = path.replace(&root.display().to_string(), "<root>");
                w.plan(
                    &reads_plan_file(&named),
                    &gui_plan(serde_json::json!({ "extra": format!("--data={path}") })),
                );
            }
            for word in ov.words.iter_mut().chain(ov.paths.iter_mut()) {
                *word = word.replace(&root.display().to_string(), "<root>");
            }
            overlays.push(ov);
        }
        drop(w);
        roots.push(root);
    }
    (roots, overlays)
}

/// How the web refuses a launch that reads restricted data, whatever it
/// reads: the one answer a world may give where Ø accepts.
const LAUNCH_REFUSAL: &str = "403 Forbidden application/json\n\
    {\"error\":\"this launch reads restricted data; run it on this host's CLI\"}";

/// What differs between world Ø and A or B, and what else is wrong.
fn triplet_problems() -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let (roots, overlays) = build_triplet(dir.path());
    let probes = probes(&overlays[0], &overlays[1]);
    let asks = every_ask(&probes);
    let before: Vec<_> = roots.iter().map(|root| stores_of(root)).collect();
    let answers: Vec<Vec<Answer>> = std::thread::scope(|scope| {
        let asks = &asks;
        let handles: Vec<_> = roots
            .iter()
            .map(|root| scope.spawn(move || ask_world(root, asks)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    if let Some(dump) = std::env::var_os("BLUT_EXPORT_MATRIX_DUMP") {
        let path = PathBuf::from(dump).join("triplet.json");
        std::fs::write(path, serde_json::to_string_pretty(&answers).unwrap()).unwrap();
    }
    let mut problems = Vec::new();
    for (world, root) in roots.iter().enumerate() {
        for ((name, was), (_, is)) in before[world].iter().zip(stores_of(root)) {
            if *was != is {
                problems.push(format!("an export changed {name} in world {world}"));
            }
        }
    }
    let forbidden_all: Vec<String> = overlays.iter().flat_map(forbidden).collect();
    let mut compared: BTreeMap<String, usize> = BTreeMap::new();
    for (i, (surface, _, check)) in asks.iter().enumerate() {
        let o = &answers[0][i];
        for (world, answer) in answers.iter().enumerate() {
            let answer = &answer[i];
            let found = leaks(answer_text(answer), &forbidden_all);
            if !found.is_empty() {
                problems.push(format!(
                    "{surface:?} {}: names {found:?} in world {world}\n{}",
                    answer.ask, answer.raw
                ));
            }
            if answer.raw.contains("is not inside a class") {
                problems.push(format!(
                    "{surface:?} {}: the Gatekeeper refused a naked leaf in world {world}",
                    answer.ask
                ));
            }
        }
        *compared.entry(format!("{surface:?}")).or_default() += 1;
        // A launch that reads what a restricted world holds (the record, or
        // a folder it lies in) is refused there, with text that names
        // nothing, and is answered as in Ø everywhere else.
        let launch_refusal = |a: &Answer| a.out.trim_end() == LAUNCH_REFUSAL;
        if let Check::RefusedIn(holder) = check {
            let holder = &answers[holder + 1][i];
            if !launch_refusal(holder) {
                problems.push(format!(
                    "{surface:?} {}: a launch that reads restricted data was not refused\n{}",
                    holder.ask, holder.raw
                ));
            }
        }
        for (world, name) in [(1, "A"), (2, "B")] {
            let other = &answers[world][i];
            let refused_launch = matches!(check, Check::RefusedIn(_)) && launch_refusal(other);
            if other.out != o.out && !refused_launch {
                problems.push(format!(
                    "{surface:?} {}: world {name} answers otherwise than Ø\n--- Ø\n{}\n--- {name}\n{}",
                    o.ask, o.out, other.out
                ));
            }
        }
    }
    // Every surface is compared, a launch's answer too: a launch is refused
    // or accepted alike whatever restricted data the stores hold.
    for surface in EXPORT_SURFACES {
        if !compared.contains_key(&format!("{surface:?}")) {
            problems.push(format!("{surface:?}: no ask compared across the worlds"));
        }
    }
    // Not vacuous: Ø shows its open data where an export shows it, the
    // short hex tokens and keys of TOKEN_JOB as themselves.
    let o = open_ids();
    let shown = |needle: &str| answers[0].iter().any(|a| a.raw.contains(needle));
    for needle in [
        o.model.as_str(),
        o.o1.as_str(),
        &down_hash()[..16],
        &new_job(POOL_JOB),
    ] {
        if !shown(needle) {
            problems.push(format!("world Ø shows {needle} nowhere"));
        }
    }
    // The open job's lease is live: Ø's queue counts its slot, and A and B,
    // whose restricted job holds the other, answer the same.
    if !shown(r#"{"name":"licence","used":1}"#) {
        problems.push("world Ø's queue counts no slot of the pool".into());
    }
    let of_tokens: Vec<&Answer> = answers[0]
        .iter()
        .filter(|a| a.ask.contains(&token_hash()))
        .collect();
    for token in SHORT_HEX {
        let quoted = format!("\"{token}\"");
        if !of_tokens.iter().any(|a| a.raw.contains(&quoted)) {
            problems.push(format!(
                "world Ø shows the token {token} in no answer about {}",
                token_hash()
            ));
        }
    }
    problems
}

/// G9, G10, G11: every surface answers A and B byte for byte as it answers
/// world Ø, which holds the same open data and nothing restricted: a trace
/// that walked past the withheld hop, a cost total that kept the withheld
/// job's row, and a list that said it was partial, each fail here.
#[test]
fn every_surface_answers_a_and_b_as_open_only_world_o() {
    let problems = triplet_problems();
    assert!(problems.is_empty(), "{}", problems.join("\n\n"));
}

/// §15 for the run diff, which no web route serves yet (`lineage_view`
/// refuses) and the CLI shows only as a local view: the boundary's diff of
/// each pair of the open runs the triplet's worlds share answers A and B
/// byte for byte as Ø. In A and B the downstream job read the withheld hop
/// and the hop's open maker made it, so a diff that showed an input slot
/// for either (a `withheld` placeholder, or an input of an edge to a
/// withheld output) answers otherwise.
#[test]
fn the_run_diff_answers_a_and_b_as_world_o() {
    let dir = tempfile::tempdir().unwrap();
    let (roots, _) = build_triplet(dir.path());
    let o = open_ids();
    let runs = [
        o.o1.clone(),
        o.o2.clone(),
        old_job(DOWN_JOB),
        new_job(UPHOP_JOB),
        new_job(TOKEN_JOB),
    ];
    let diffs = |root: &Path| -> Vec<Option<String>> {
        let stores = blut::export::Stores::under(root);
        let db = stores.open_lineage().unwrap().unwrap();
        let boundary = blut::export::ExportBoundary::open(&db, &stores).unwrap();
        let mut out = Vec::new();
        for a in &runs {
            for b in &runs {
                out.push(match boundary.diff(a, b).unwrap() {
                    blut::export::Found::Shown(diff) => Some(
                        blut_types::cloud::gatekeeper::to_string(&diff)
                            .unwrap()
                            .replace(&root.display().to_string(), "<root>"),
                    ),
                    _ => None,
                });
            }
        }
        out
    };
    let worlds: Vec<Vec<Option<String>>> = roots.iter().map(|r| diffs(r)).collect();
    let mut problems = Vec::new();
    let pairs = runs.iter().flat_map(|a| runs.iter().map(move |b| (a, b)));
    for (i, (a, b)) in pairs.enumerate() {
        for (world, name) in [(1, "A"), (2, "B")] {
            if worlds[world][i] != worlds[0][i] {
                problems.push(format!(
                    "diff {a} {b}: world {name} answers otherwise than Ø\n--- Ø\n{:?}\n--- {name}\n{:?}",
                    worlds[0][i], worlds[world][i]
                ));
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n\n"));
    // Not vacuous: every pair is shown, and a pair whose inputs differ
    // shows them.
    assert!(worlds[0].iter().all(Option::is_some), "{:?}", worlds[0]);
    assert!(
        worlds[0]
            .iter()
            .flatten()
            .any(|d| d.contains("input_hashes") && d.contains(&o.src)),
        "{:?}",
        worlds[0]
    );
}

/// The fixtures hold what they withhold: a local view (the lineage index
/// without the boundary, the boundary's own reasons) names every restricted
/// hash of each shape, so a clean matrix is not a fixture that seeded
/// nothing.
#[test]
#[allow(clippy::disallowed_methods)] // the local view is the point here
fn fixtures_hold_what_they_withhold() {
    for &shape in SHAPES {
        if matches!(
            shape,
            Shape::S8LegacyUppercase | Shape::S14MissingMarker | Shape::S17RegistryAbsent
        ) {
            continue;
        }
        let dir = tempfile::tempdir().unwrap();
        let w = World::new(dir.path());
        build_open(&w);
        let ov = build_overlay(&w, shape, 0);
        w.seal();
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
            .any(|h| !boundary.allows(blut::export::Subject::Hash(h)).unwrap())
            || ov.words.iter().any(|w| {
                blut::export::looks_like_job_id(w)
                    && !boundary.allows(blut::export::Subject::Job(w)).unwrap()
            });
        assert!(any_withheld, "{shape:?}: the boundary withholds nothing");
        // What must show does.
        for down in &ov.shown {
            assert!(
                boundary.allows(blut::export::Subject::Hash(down)).unwrap(),
                "{shape:?}: {down} downstream of a hash withheld by name is withheld"
            );
        }
    }
}

/// A shown card that does not verify is caught, on the CLI and the web; one
/// that verifies, a text card and a refusal are not.
#[test]
fn detector_catches_a_card_that_does_not_verify() {
    let card = blut::lineage_report::LicensedModelCard::new(
        blut::lineage_report::ModelCard::new(blut::lineage_report::CardContent::new(hx(
            "0de1", '1',
        ))),
        Default::default(),
    );
    let good = serde_json::to_string_pretty(&card).unwrap();
    let mut tampered: serde_json::Value = serde_json::from_str(&good).unwrap();
    tampered["recipe"] = serde_json::json!("demo --init [withheld]");
    let answer = |surface: &str, raw: String| Answer {
        surface: surface.into(),
        raw,
        ..Default::default()
    };
    for (surface, raw) in [
        ("CliLineageCard", format!("0\n{tampered}\n\n--stderr--\n")),
        (
            "WebLineageCard",
            format!("200 OK application/json\n{tampered}"),
        ),
    ] {
        assert!(
            unverified_card(&answer(surface, raw)).is_some(),
            "{surface}"
        );
    }
    for (surface, raw) in [
        ("CliLineageCard", format!("0\n{good}\n\n--stderr--\n")),
        ("WebLineageCard", format!("200 OK application/json\n{good}")),
        (
            "CliLineageCard",
            "0\nmodel     : 0de1\n\n--stderr--\n".into(),
        ),
        (
            "WebLineageCard",
            "404 Not Found application/json\n{\"error\":\"x\"}".into(),
        ),
        ("WebJobs", format!("200 OK application/json\n{tampered}")),
    ] {
        assert!(
            unverified_card(&answer(surface, raw)).is_none(),
            "{surface}"
        );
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
        "after:20260101-000000-000000777".into(),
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
    assert_ne!(
        normalize("behind 3 higher-priority node(s)", Path::new("/r")),
        normalize("behind 5 higher-priority node(s)", Path::new("/r"))
    );
    // A time of the clock now is hidden, in seconds or milliseconds; any
    // other long number is not: a restricted job's time ([`FAR_FUTURE`]),
    // the fixtures' fixed times, a count.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    let (s, ms) = (now.as_secs(), now.as_millis());
    assert_eq!(
        normalize(&format!("at {s} and {ms}"), Path::new("/r")),
        normalize(&format!("at {} and {}", s - 60, ms + 1), Path::new("/r"))
    );
    for (a, b) in [
        (s, FAR_FUTURE),
        (1_796_119_501_500, 1_796_119_501_501),
        (12_345_678_901, 12_345_678_902),
    ] {
        assert_ne!(
            normalize(&format!("at {a}"), Path::new("/r")),
            normalize(&format!("at {b}"), Path::new("/r")),
            "{a} {b}"
        );
    }
    assert_eq!(
        normalize("on box at 2026-12-22 19:10:57Z", Path::new("/r")),
        normalize("on box at 2026-12-22 19:10:58Z", Path::new("/r"))
    );
    // A running node's elapsed time, in JSON and as a text row ends; a
    // count beside it is still compared.
    assert_eq!(
        normalize(r#"{"elapsed_ms":2026379929,"n":1}"#, Path::new("/r")),
        normalize(r#"{"elapsed_ms":2026382433,"n":1}"#, Path::new("/r"))
    );
    assert_ne!(
        normalize(r#"{"elapsed_ms":2026379929,"n":1}"#, Path::new("/r")),
        normalize(r#"{"elapsed_ms":2026379929,"n":2}"#, Path::new("/r"))
    );
    assert_eq!(
        normalize("job  0  running  -        23d10h", Path::new("/r")),
        normalize("job  0  running  -        23d11h", Path::new("/r"))
    );
    assert_ne!(
        normalize("licence  2      1", Path::new("/r")),
        normalize("licence  2      2", Path::new("/r"))
    );
    // A refusal is told apart from an answer.
    let answer = |raw: &str| Answer {
        raw: raw.into(),
        ..Answer::default()
    };
    assert!(refused_403(&answer("403 Forbidden application/json\n{}")));
    assert!(!refused_403(&answer("202 Accepted application/json\n{}")));
    assert!(refused_view(&answer(
        "0\n\n--stderr--\nerror: export refused"
    )));
    assert!(!refused_view(&answer("200 OK application/json\n[]")));
}

// ── the surface registry, held to the code ──────────────────────────

/// One probe of each kind, for the guards.
fn sample_probes() -> Vec<Probe> {
    vec![
        Probe::Id("abcdef0123456789".into()),
        Probe::Model("m".into(), "clinical/prod".into()),
        Probe::Path("<root>/x.edf".into(), 0),
    ]
}

/// Every variant of [`ExportSurface`] is listed once in `EXPORT_SURFACES`.
#[test]
fn every_export_surface_is_listed_once() {
    for &surface in EXPORT_SURFACES {
        assert!(
            sample_probes()
                .iter()
                .any(|p| !drive(surface, p).is_empty()),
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
            | ExportSurface::WebCost
            | ExportSurface::WebPlanRun
            | ExportSurface::WebHostPresence
            | ExportSurface::WebHostOutside => EXPORT_SURFACES.contains(&s),
        }
    };
    for &surface in EXPORT_SURFACES {
        assert!(listed(surface));
    }
    assert_eq!(
        EXPORT_SURFACES.len(),
        20,
        "a new surface: list it and drive it"
    );
}

/// Whether the request path `uri` (its query ignored) is one the route
/// `template` serves: `{x}` matches one segment, `{*x}` the rest.
fn route_serves(template: &str, uri: &str) -> bool {
    let path = uri.split('?').next().unwrap_or(uri);
    let mut want = template.split('/');
    let mut got = path.split('/');
    loop {
        match (want.next(), got.next()) {
            (None, None) => return true,
            (Some(w), Some(_)) if w.starts_with("{*") => return true,
            (Some(w), Some(g)) if w.starts_with('{') && !g.is_empty() => {}
            (Some(w), Some(g)) if w == g => {}
            _ => return false,
        }
    }
}

/// Every route and every command classified as an export is one the matrix
/// asks: a new export route that reuses an existing surface is not
/// classified-but-undriven.
#[test]
fn every_export_route_and_command_is_driven() {
    let mut asks = Vec::new();
    for &surface in EXPORT_SURFACES {
        for probe in sample_probes() {
            asks.extend(
                drive(surface, &probe)
                    .into_iter()
                    .map(|(a, _)| (surface, a)),
            );
        }
    }
    for (route, class) in WEB_ROUTES {
        let Class::Export(surface) = class else {
            continue;
        };
        assert!(
            asks.iter().any(|(s, a)| s == surface
                && matches!(a, Ask::Web(_, uri, _) if route_serves(route, uri))),
            "the export route {route} is classified {surface:?}, but its driver never asks it"
        );
    }
    for (command, class) in CLI_COMMANDS {
        let Class::Export(surface) = class else {
            continue;
        };
        let words: Vec<&str> = command.split_whitespace().collect();
        assert!(
            asks.iter().any(|(s, a)| s == surface
                && matches!(a, Ask::Cli(args)
                if words.iter().all(|w| args.iter().any(|a| a == w))
                    && args[1..].starts_with(
                        &words
                            .iter()
                            .filter(|w| !w.starts_with("--"))
                            .map(|w| w.to_string())
                            .collect::<Vec<_>>()
                    ))),
            "the export command `{command}` is classified {surface:?}, but its driver never runs it"
        );
    }
    // A planted undriven route is caught.
    assert!(route_serves(
        "/api/exp/{exp}/runs",
        "/api/exp/digits/runs?format=html"
    ));
    assert!(!route_serves("/api/exp/{exp}/runs", "/api/exp/digits"));
    assert!(route_serves("/{*path}", "/a/b"));
}

// ── source guards ───────────────────────────────────────────────────
//
// Every scan below parses with `syn` and leaves out only what is marked
// `#[cfg(test)]` (an item at any depth, or a module file its parent declares
// under it): code after a test module, and a file whose path happens to hold
// `test`, are scanned like any other (docs/EXPORT_BOUNDARY.md §15).

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every `.rs` file under `dir`: build output, version control and a crate's
/// own `tests/` folder left out.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let crate_root = dir.join("Cargo.toml").is_file();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if name == "target" || name.starts_with('.') || (crate_root && name == "tests") {
                continue;
            }
            rust_files(&path, out);
        } else if name.ends_with(".rs") {
            out.push(path);
        }
    }
}

/// Whether `attrs` hold an item to test builds: `#[cfg(test)]`, or
/// `#[cfg(all(.., test, ..))]`.
fn cfg_test(attrs: &[syn::Attribute]) -> bool {
    fn test_only(meta: &syn::Meta) -> bool {
        match meta {
            syn::Meta::Path(path) => path.is_ident("test"),
            syn::Meta::List(list) if list.path.is_ident("all") => list
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
                )
                .is_ok_and(|all| all.iter().any(test_only)),
            _ => false,
        }
    }
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg") && attr.parse_args::<syn::Meta>().is_ok_and(|m| test_only(&m))
    })
}

fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
    use syn::Item;
    match item {
        Item::Const(i) => &i.attrs,
        Item::Enum(i) => &i.attrs,
        Item::ExternCrate(i) => &i.attrs,
        Item::Fn(i) => &i.attrs,
        Item::ForeignMod(i) => &i.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Macro(i) => &i.attrs,
        Item::Mod(i) => &i.attrs,
        Item::Static(i) => &i.attrs,
        Item::Struct(i) => &i.attrs,
        Item::Trait(i) => &i.attrs,
        Item::TraitAlias(i) => &i.attrs,
        Item::Type(i) => &i.attrs,
        Item::Union(i) => &i.attrs,
        Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

fn impl_item_attrs(item: &syn::ImplItem) -> &[syn::Attribute] {
    match item {
        syn::ImplItem::Const(i) => &i.attrs,
        syn::ImplItem::Fn(i) => &i.attrs,
        syn::ImplItem::Type(i) => &i.attrs,
        syn::ImplItem::Macro(i) => &i.attrs,
        _ => &[],
    }
}

fn trait_item_attrs(item: &syn::TraitItem) -> &[syn::Attribute] {
    match item {
        syn::TraitItem::Const(i) => &i.attrs,
        syn::TraitItem::Fn(i) => &i.attrs,
        syn::TraitItem::Type(i) => &i.attrs,
        syn::TraitItem::Macro(i) => &i.attrs,
        _ => &[],
    }
}

/// The span `node` covers, from its first attribute to its last token.
fn covered<T: syn::spanned::Spanned>(
    attrs: &[syn::Attribute],
    node: &T,
) -> (LineColumn, LineColumn) {
    let start = attrs
        .first()
        .map_or_else(|| node.span().start(), |a| a.pound_token.span.start());
    (start, node.span().end())
}

use proc_macro2::LineColumn;

/// Take out of `items`, at any depth, every item marked `#[cfg(test)]`,
/// adding the span of each to `cut`.
fn strip_items(items: &mut Vec<syn::Item>, cut: &mut Vec<(LineColumn, LineColumn)>) {
    items.retain(|item| {
        let test = cfg_test(item_attrs(item));
        if test {
            cut.push(covered(item_attrs(item), item));
        }
        !test
    });
    for item in items {
        match item {
            syn::Item::Mod(m) => {
                if let Some((_, inner)) = &mut m.content {
                    strip_items(inner, cut);
                }
            }
            syn::Item::Impl(i) => i.items.retain(|ii| {
                let test = cfg_test(impl_item_attrs(ii));
                if test {
                    cut.push(covered(impl_item_attrs(ii), ii));
                }
                !test
            }),
            syn::Item::Trait(t) => t.items.retain(|ti| {
                let test = cfg_test(trait_item_attrs(ti));
                if test {
                    cut.push(covered(trait_item_attrs(ti), ti));
                }
                !test
            }),
            _ => {}
        }
    }
}

/// The byte offset of `at` in `text`, whose lines begin at `starts`.
fn offset(text: &str, starts: &[usize], at: LineColumn) -> usize {
    let line = starts[at.line - 1];
    text[line..]
        .char_indices()
        .nth(at.column)
        .map_or(text.len(), |(i, _)| line + i)
}

fn line_starts(text: &str) -> Vec<usize> {
    std::iter::once(0)
        .chain(text.match_indices('\n').map(|(i, _)| i + 1))
        .collect()
}

/// The code of `text` without its test items: the syntax tree with every
/// item marked `#[cfg(test)]` taken out, and the text with each blanked
/// (spaces, line breaks kept). `None` when the whole file is test code
/// (`#![cfg(test)]`).
fn strip_tests(text: &str, what: &str) -> Option<(syn::File, String)> {
    let mut ast = syn::parse_file(text).unwrap_or_else(|e| panic!("{what} does not parse: {e}"));
    if cfg_test(&ast.attrs) {
        return None;
    }
    let mut cut = Vec::new();
    strip_items(&mut ast.items, &mut cut);
    let starts = line_starts(text);
    let ranges: Vec<(usize, usize)> = cut
        .iter()
        .map(|(a, b)| (offset(text, &starts, *a), offset(text, &starts, *b)))
        .collect();
    let code = text
        .char_indices()
        .map(|(i, c)| {
            if c != '\n' && ranges.iter().any(|(a, b)| (*a..*b).contains(&i)) {
                ' '
            } else {
                c
            }
        })
        .collect();
    Some((ast, code))
}

/// The files and folders of the modules `file` declares only under
/// `#[cfg(test)]` (`mod tests;`, with or without `#[path]`). A file that a
/// declaration with no `cfg(test)` also names ships
/// (`#[cfg(test)] mod m; #[cfg(not(test))] mod m;`), and is not one.
fn test_modules(file: &Path, ast: &syn::File) -> Vec<PathBuf> {
    let dir = file.parent().unwrap();
    let name = file.file_name().unwrap().to_string_lossy();
    let base = if matches!(name.as_ref(), "lib.rs" | "main.rs" | "mod.rs") {
        dir.to_path_buf()
    } else {
        dir.join(file.file_stem().unwrap())
    };
    let mut test = Vec::new();
    let mut shipped = Vec::new();
    for item in &ast.items {
        let syn::Item::Mod(module) = item else {
            continue;
        };
        if module.content.is_some() {
            continue;
        }
        let explicit = module.attrs.iter().find_map(|attr| {
            let syn::Meta::NameValue(meta) = &attr.meta else {
                return None;
            };
            let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(path),
                ..
            }) = &meta.value
            else {
                return None;
            };
            meta.path.is_ident("path").then(|| dir.join(path.value()))
        });
        let paths = match explicit {
            Some(path) => [path.with_extension(""), path],
            None => {
                let module_dir = base.join(module.ident.to_string());
                [module_dir.with_extension("rs"), module_dir]
            }
        };
        if cfg_test(&module.attrs) {
            test.extend(paths);
        } else {
            shipped.extend(paths);
        }
    }
    test.retain(|path| !shipped.contains(path));
    test
}

/// A shipped source file, its test items left out.
struct Source {
    /// Its path from the repository root, `/`-separated.
    rel: String,
    /// Its syntax tree.
    ast: syn::File,
    /// Its text, test items blanked.
    code: String,
    /// What its code names and calls.
    uses: Uses,
}

/// Every shipped source of the engine (`src/`) and of each crate
/// (`crates/*/src`), parsed.
fn sources() -> Vec<Source> {
    let mut files = Vec::new();
    rust_files(&repo().join("src"), &mut files);
    for entry in std::fs::read_dir(repo().join("crates")).unwrap().flatten() {
        let src = entry.path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    let root = std::fs::canonicalize(repo()).unwrap();
    let mut parsed = Vec::new();
    let mut test_only: Vec<PathBuf> = Vec::new();
    for file in files {
        let file = std::fs::canonicalize(&file).unwrap();
        let rel = file
            .strip_prefix(&root)
            .unwrap()
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let text = std::fs::read_to_string(&file).unwrap();
        let Some((ast, code)) = strip_tests(&text, &rel) else {
            continue;
        };
        test_only.extend(test_modules(&file, &syn::parse_file(&text).unwrap()));
        parsed.push((file, rel, ast, code));
    }
    parsed
        .into_iter()
        .filter(|(file, ..)| !test_only.iter().any(|skip| file.starts_with(skip)))
        .map(|(_, rel, ast, code)| {
            let uses = Uses::of(&ast, &code);
            Source {
                rel,
                ast,
                code,
                uses,
            }
        })
        .collect()
}

/// A planted source, as [`sources`] reads one.
fn planted_source(rel: &str, text: &str) -> Source {
    let (ast, code) = strip_tests(text, rel).expect("the plant is not test code");
    let uses = Uses::of(&ast, &code);
    Source {
        rel: rel.to_string(),
        ast,
        code,
        uses,
    }
}

/// What `.route(…)`-like call registers: the method, and its first argument
/// as written.
#[derive(Clone, Debug, PartialEq)]
struct Registration {
    method: String,
    /// The literal path, when the first argument is one.
    path: Option<String>,
    /// The first argument, as written, whitespace dropped.
    arg: String,
    /// The handlers its other arguments name (`get(m::f).post(g)`).
    handlers: Vec<String>,
}

/// The router calls that register routes.
const ROUTER_CALLS: &[&str] = &[
    "route",
    "nest",
    "nest_service",
    "route_service",
    "fallback",
    "fallback_service",
    "merge",
];

/// The method routers a handler is named in.
const METHOD_ROUTERS: &[&str] = &["get", "post", "put", "patch", "delete", "any"];

/// What a source names and calls, test code left out.
#[derive(Default)]
struct Uses {
    /// Each router call.
    routes: Vec<Registration>,
    /// Each `Command::new(…)` argument (clap's left out): `"prog"` for a
    /// literal, else the expression as written, whitespace dropped.
    commands: Vec<String>,
    /// Every method called.
    methods: BTreeSet<String>,
    /// Every function called, by its path (`a::b::f`).
    calls: BTreeSet<String>,
    /// Every path named: in an expression, a type, a pattern, a macro or a
    /// `use`, its segments joined by `::`.
    paths: BTreeSet<String>,
}

fn path_text(path: &syn::Path) -> String {
    path.segments
        .iter()
        .map(|s| s.ident.to_string())
        .collect::<Vec<_>>()
        .join("::")
}

/// The path `expr` is, when it is one (`m::f`, `&x`).
fn expr_path(expr: &syn::Expr) -> Option<String> {
    match expr {
        syn::Expr::Path(p) => Some(path_text(&p.path)),
        syn::Expr::Reference(r) => expr_path(&r.expr),
        _ => None,
    }
}

/// The handlers the method routers in `exprs` name.
fn handlers_in<'a>(exprs: impl Iterator<Item = &'a syn::Expr>) -> Vec<String> {
    struct Handlers(Vec<String>);
    impl<'ast> syn::visit::Visit<'ast> for Handlers {
        fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
            if let Some(f) = expr_path(&call.func)
                && METHOD_ROUTERS.contains(&f.as_str())
                && let Some(h) = call.args.first().and_then(expr_path)
            {
                self.0.push(h);
            }
            syn::visit::visit_expr_call(self, call);
        }
        fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
            if METHOD_ROUTERS.contains(&call.method.to_string().as_str())
                && let Some(h) = call.args.first().and_then(expr_path)
            {
                self.0.push(h);
            }
            syn::visit::visit_expr_method_call(self, call);
        }
    }
    let mut found = Handlers(Vec::new());
    for expr in exprs {
        syn::visit::Visit::visit_expr(&mut found, expr);
    }
    found.0.sort();
    found.0.dedup();
    found.0
}

struct UsesScan<'t> {
    uses: Uses,
    text: &'t str,
    starts: Vec<usize>,
    /// Whether the file imports clap's `Command`, so `Command::new` is a
    /// clap command, not a process.
    clap_command: bool,
}

impl UsesScan<'_> {
    fn written<T: syn::spanned::Spanned>(&self, node: &T) -> String {
        let span = node.span();
        let a = offset(self.text, &self.starts, span.start());
        let b = offset(self.text, &self.starts, span.end());
        self.text[a..b].split_whitespace().collect()
    }

    /// The code a macro's `tokens` hold, which `syn` leaves unparsed
    /// (`vec![…]`, `dbg!(…)`, `tokio::select! { … }`): as expressions or
    /// statements when they are; otherwise token by token, each path, call
    /// (`a::f(…)`) and method call (`.m(…)`) parsed and visited on its own,
    /// and each group scanned again. A path that parses as no expression
    /// (`$crate::f`) is still a path it names.
    fn scan_tokens(&mut self, tokens: proc_macro2::TokenStream) {
        use proc_macro2::{Delimiter, Ident, Punct, Spacing, TokenTree};
        use syn::parse::Parser as _;
        use syn::visit::Visit as _;
        let exprs = syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated;
        if let Ok(exprs) = exprs.parse2(tokens.clone()) {
            for expr in &exprs {
                self.visit_expr(expr);
            }
            return;
        }
        if let Ok(stmts) = syn::Block::parse_within.parse2(tokens.clone()) {
            for stmt in &stmts {
                self.visit_stmt(stmt);
            }
            return;
        }
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        let mut i = 0;
        while i < trees.len() {
            if !matches!(trees[i], TokenTree::Ident(_)) {
                if let TokenTree::Group(group) = &trees[i] {
                    self.scan_tokens(group.stream());
                }
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while let [
                TokenTree::Punct(a),
                TokenTree::Punct(b),
                TokenTree::Ident(_),
                ..,
            ] = &trees[end.min(trees.len())..]
                && a.as_char() == ':'
                && b.as_char() == ':'
            {
                end += 3;
            }
            let method = end == i + 1
                && i > 0
                && matches!(&trees[i - 1], TokenTree::Punct(p) if p.as_char() == '.');
            let call = matches!(
                trees.get(end),
                Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis
            );
            let taken = if call { end + 1 } else { end };
            let mut code: Vec<TokenTree> = Vec::new();
            if method {
                code.push(TokenTree::Ident(Ident::new(
                    "receiver",
                    proc_macro2::Span::call_site(),
                )));
                code.push(TokenTree::Punct(Punct::new('.', Spacing::Alone)));
            }
            code.extend(trees[i..taken].iter().cloned());
            match syn::parse2::<syn::Expr>(code.into_iter().collect()) {
                Ok(expr) => self.visit_expr(&expr),
                Err(_) => {
                    let path: Vec<String> = trees[i..end]
                        .iter()
                        .filter_map(|t| match t {
                            TokenTree::Ident(ident) => Some(ident.to_string()),
                            _ => None,
                        })
                        .collect();
                    self.uses.paths.insert(path.join("::"));
                    if call && let TokenTree::Group(group) = &trees[end] {
                        self.scan_tokens(group.stream());
                    }
                }
            }
            i = taken;
        }
    }
}

impl<'ast> syn::visit::Visit<'ast> for UsesScan<'_> {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        if !cfg_test(item_attrs(item)) {
            syn::visit::visit_item(self, item);
        }
    }
    fn visit_local(&mut self, local: &'ast syn::Local) {
        if !cfg_test(&local.attrs) {
            syn::visit::visit_local(self, local);
        }
    }
    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        let method = call.method.to_string();
        if ROUTER_CALLS.contains(&method.as_str())
            && let Some(first) = call.args.first()
        {
            let path = match first {
                syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(s),
                    ..
                }) => Some(s.value()),
                _ => None,
            };
            self.uses.routes.push(Registration {
                method: method.clone(),
                path,
                arg: self.written(first),
                handlers: handlers_in(call.args.iter().skip(1)),
            });
        }
        self.uses.methods.insert(method);
        syn::visit::visit_expr_method_call(self, call);
    }
    fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
        if let syn::Expr::Path(func) = &*call.func {
            let path = path_text(&func.path);
            let process = path.ends_with("Command::new")
                && !path.starts_with("clap::")
                && !(path == "Command::new" && self.clap_command);
            if process && let Some(first) = call.args.first() {
                let program = match first {
                    syn::Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(s),
                        ..
                    }) => format!("\"{}\"", s.value()),
                    other => self.written(other),
                };
                self.uses.commands.push(program);
            }
            self.uses.calls.insert(path);
        }
        syn::visit::visit_expr_call(self, call);
    }
    fn visit_path(&mut self, path: &'ast syn::Path) {
        self.uses.paths.insert(path_text(path));
        syn::visit::visit_path(self, path);
    }
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        syn::visit::visit_macro(self, mac);
        self.scan_tokens(mac.tokens.clone());
    }
    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        fn walk(tree: &syn::UseTree, prefix: &str, out: &mut BTreeSet<String>) {
            let join = |name: &str| {
                if prefix.is_empty() {
                    name.to_string()
                } else {
                    format!("{prefix}::{name}")
                }
            };
            match tree {
                syn::UseTree::Path(p) => walk(&p.tree, &join(&p.ident.to_string()), out),
                syn::UseTree::Name(n) => {
                    out.insert(join(&n.ident.to_string()));
                }
                syn::UseTree::Rename(r) => {
                    out.insert(join(&r.ident.to_string()));
                }
                syn::UseTree::Glob(_) => {
                    out.insert(join("*"));
                }
                syn::UseTree::Group(g) => {
                    for t in &g.items {
                        walk(t, prefix, out);
                    }
                }
            }
        }
        if !cfg_test(&item.attrs) {
            walk(&item.tree, "", &mut self.uses.paths);
        }
    }
}

impl Uses {
    fn of(ast: &syn::File, code: &str) -> Self {
        let clap_command = code.contains("clap::Command") || code.contains("clap::{");
        let mut scan = UsesScan {
            uses: Uses::default(),
            text: code,
            starts: line_starts(code),
            clap_command: clap_command
                && !code.contains("process::Command;")
                && !code.contains("process::{"),
        };
        syn::visit::Visit::visit_file(&mut scan, ast);
        scan.uses
    }

    /// Whether a path it names holds the segments `suffix` (`a::b`), at its
    /// end or anywhere in it (`LocalOnly` in `LocalOnly::box_owner`).
    fn names(&self, suffix: &str) -> bool {
        self.paths.iter().any(|p| {
            p == suffix
                || p.ends_with(&format!("::{suffix}"))
                || p.starts_with(&format!("{suffix}::"))
                || p.contains(&format!("::{suffix}::"))
        })
    }

    /// Whether a path it names begins with `prefix` (`reqwest`).
    fn names_crate(&self, prefix: &str) -> bool {
        self.paths
            .iter()
            .any(|p| p == prefix || p.starts_with(&format!("{prefix}::")))
    }

    /// Whether it calls `name`, as a method or a function.
    fn calls_fn(&self, name: &str) -> bool {
        self.methods.contains(name)
            || self
                .calls
                .iter()
                .any(|c| c == name || c.ends_with(&format!("::{name}")))
    }
}

/// What a route registration names: its literal path, or `<non-literal>`.
const NON_LITERAL: &str = "<non-literal>";

/// The web sidecar's route table, from which its router is built.
const ROUTE_TABLE: &str = "crates/blut-web/src/routes.rs";

/// The one route registration whose path is not a literal: the router is
/// built by iterating the table (`.route(route.path, method)`), whose
/// entries name their paths as literals.
const TABLE_REGISTRATION: &str = "route.path";

/// The entries of the route table `ast` holds (`static ROUTES`): each path,
/// with the handlers its entry names (`api("PATH", || get(m::f))`). A
/// handler is named from the crate root (`crate::` dropped). An `off` entry
/// is served by `gui::off`, read as `gui::mod::off`.
fn table_entries(ast: &syn::File) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for item in &ast.items {
        let syn::Item::Static(table) = item else {
            continue;
        };
        if table.ident != "ROUTES" {
            continue;
        }
        let syn::Expr::Reference(reference) = &*table.expr else {
            continue;
        };
        let syn::Expr::Array(entries) = &*reference.expr else {
            continue;
        };
        for entry in &entries.elems {
            let syn::Expr::Call(call) = entry else {
                continue;
            };
            let Some(ctor) = expr_path(&call.func) else {
                continue;
            };
            let Some(syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(path),
                ..
            })) = call.args.first()
            else {
                continue;
            };
            let mut handlers = Vec::new();
            if ctor == "off" {
                // `any(gui::off)`: the fn of `gui/mod.rs`, so the guard reads
                // that file and not the whole `gui` package.
                handlers.push("gui::mod::off".to_string());
            }
            handlers.extend(
                handlers_in(call.args.iter().skip(1))
                    .into_iter()
                    .map(|h| h.strip_prefix("crate::").unwrap_or(&h).to_string()),
            );
            out.push((path.value(), handlers));
        }
    }
    out
}

/// [`table_entries`] of the source `text`.
fn table_routes_with_handlers(text: &str) -> Vec<(String, Vec<String>)> {
    table_entries(&syn::parse_file(text).unwrap())
}

/// Each `.route("PATH", …)` the source `text` registers, with the handlers
/// its registration names (`.route("PATH", get(m::f).put(g))`).
fn routes_with_handlers(text: &str) -> Vec<(String, Vec<String>)> {
    let Some((ast, code)) = strip_tests(text, "a source") else {
        return Vec::new();
    };
    Uses::of(&ast, &code)
        .routes
        .into_iter()
        .filter(|r| r.method == "route")
        .filter_map(|r| Some((r.path?, r.handlers)))
        .collect()
}

/// The route paths `src` registers: its `.route("…")` literals (a path that
/// is not one reads [`NON_LITERAL`]) and, for the route table, its entries
/// in place of the iteration over them.
fn registered_routes(src: &Source) -> Vec<String> {
    let mut out = Vec::new();
    let mut iterations = 0;
    for r in src.uses.routes.iter().filter(|r| r.method == "route") {
        match &r.path {
            Some(path) => out.push(path.clone()),
            None if src.rel == ROUTE_TABLE && r.arg == TABLE_REGISTRATION => iterations += 1,
            None => out.push(NON_LITERAL.to_string()),
        }
    }
    if src.rel == ROUTE_TABLE {
        // The read side, the GUI, the Computer page's controls and the
        // routes that say a part is off.
        assert_eq!(
            iterations, 4,
            "{ROUTE_TABLE} builds its router by iterating the table, once per state"
        );
        out.extend(table_entries(&src.ast).into_iter().map(|(path, _)| path));
    }
    out
}

/// Where a router combinator may appear: the route table merges the GUI's
/// routes (or the routes that say it is off), each an entry of the table,
/// and gives each method router and the whole server a stamped fallback
/// (`stamp::method_not_allowed`, `stamp::not_found`), which adds no path.
const ALLOWED_COMBINATORS: &[(&str, &str)] = &[
    ("crates/blut-web/src/routes.rs", "merge"),
    ("crates/blut-web/src/routes.rs", "fallback"),
];

/// The web sources and the other sidecars' sources that serve HTTP (they
/// name `axum`).
fn router_sources(all: &[Source]) -> impl Iterator<Item = &Source> {
    all.iter()
        .filter(|s| s.rel.starts_with("crates/") && s.uses.names_crate("axum"))
}

/// What is wrong with the routes `all` registers: an unclassified or
/// non-literal route, a classified route that does not exist, a combinator
/// outside [`ALLOWED_COMBINATORS`], a sidecar route not in
/// `SIDECAR_ROUTES`.
fn route_problems(all: &[Source]) -> Vec<String> {
    let mut problems = Vec::new();
    let mut found = Vec::new();
    let mut sidecar = Vec::new();
    for src in all
        .iter()
        .filter(|s| s.rel.starts_with("crates/blut-web/src/"))
    {
        found.extend(registered_routes(src));
    }
    for src in router_sources(all) {
        for r in &src.uses.routes {
            if r.method != "route"
                && !ALLOWED_COMBINATORS.contains(&(src.rel.as_str(), r.method.as_str()))
            {
                problems.push(format!(
                    "{}: adds routes with .{}(): classify what it serves",
                    src.rel, r.method
                ));
            }
        }
        if src.rel.starts_with("crates/blut-web/") {
            continue;
        }
        let krate = src.rel.split('/').take(2).collect::<Vec<_>>().join("/");
        for route in registered_routes(src) {
            sidecar.push((krate.clone(), route));
        }
    }
    found.sort();
    found.dedup();
    if found.iter().any(|r| r == NON_LITERAL) {
        problems.push(
            "a blut-web route's path is not a string literal: write it as one so it can be classified".into(),
        );
    }
    let listed: Vec<&str> = WEB_ROUTES.iter().map(|(r, _)| *r).collect();
    for route in found
        .iter()
        .filter(|r| *r != NON_LITERAL && !listed.contains(&r.as_str()))
    {
        problems.push(format!("classify {route} in WEB_ROUTES"));
    }
    for route in listed.iter().filter(|r| !found.iter().any(|f| f == *r)) {
        problems.push(format!("WEB_ROUTES names {route}, which does not exist"));
    }
    sidecar.sort();
    sidecar.dedup();
    let listed: Vec<(String, String)> = SIDECAR_ROUTES
        .iter()
        .map(|(k, r, _)| (k.to_string(), r.to_string()))
        .collect();
    for route in sidecar.iter().filter(|r| !listed.contains(r)) {
        problems.push(format!("classify {route:?} in SIDECAR_ROUTES"));
    }
    for route in listed.iter().filter(|r| !sidecar.contains(r)) {
        problems.push(format!(
            "SIDECAR_ROUTES names {route:?}, which does not exist"
        ));
    }
    problems
}

/// Every web route is classified, and every classified route exists: a
/// router cannot list its routes at run time, so the source is parsed.
#[test]
fn every_web_route_is_classified() {
    let problems = route_problems(&sources());
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // Every export route's surface is one the matrix drives.
    for (_, class) in WEB_ROUTES {
        if let Class::Export(surface) = class {
            assert!(EXPORT_SURFACES.contains(surface));
        }
    }
    // The table's entries are its routes, with their handlers.
    let table = "static ROUTES: &[Route] = &[\n    api(\"/api/a\", || get(crate::a).post(m::b)),\n    \
                 gui(\"/api/g\", || {\n        get(x::y)\n    }),\n    off(\"/api/o/{*rest}\"),\n];\n";
    assert_eq!(
        table_routes_with_handlers(table),
        [
            (
                "/api/a".to_string(),
                vec!["a".to_string(), "m::b".to_string()]
            ),
            ("/api/g".to_string(), vec!["x::y".to_string()]),
            (
                "/api/o/{*rest}".to_string(),
                vec!["gui::mod::off".to_string()]
            ),
        ]
    );
    assert_eq!(
        routes_with_handlers("fn f() { x.route(\n  \"/api/new\",\n get(h::g).put(k)) }"),
        [(
            "/api/new".to_string(),
            vec!["h::g".to_string(), "k".to_string()]
        )]
    );
}

/// What reaches a store of tenant data from the web sidecar's code (the
/// authorities of docs/EXPORT_BOUNDARY.md, and the sidecar's own ways to
/// them): a route classified as reading no tenant data may use none.
const STORE_READERS: &[&str] = &[
    "blut::jobs",
    "blut::lineage_db",
    "LineageDb",
    "blut::model_registry",
    "blut::registry_db",
    "blut::datasets_db",
    "blut::dataset_sources",
    "blut::catalog",
    "blut::exp",
    "blut::queue",
    "blut::cost",
    "blut::run_ledger",
    "blut::paths",
    "blut::sla",
    "use blut::{",
    "with_boundary(",
    "exported(",
    "exportable_job(",
    "visible_ranks(",
    "stores(",
];

/// Where the handler `name` (`f`, `m::f`, `a::b::f`) that the source `from`
/// names is defined: a source file, or a module directory (ending in `/`),
/// in `sources`.
fn handler_module(sources: &BTreeMap<String, String>, from: &str, name: &str) -> String {
    let segments: Vec<&str> = name.split("::").collect();
    let modules = &segments[..segments.len() - 1];
    if modules.is_empty() {
        return from.to_string();
    }
    let base = match from.rsplit_once('/') {
        Some((dir, "lib.rs" | "mod.rs" | "main.rs")) => dir.to_string(),
        _ => from.trim_end_matches(".rs").to_string(),
    };
    let path = format!("{base}/{}", modules.join("/"));
    if sources.contains_key(&format!("{path}.rs")) {
        format!("{path}.rs")
    } else {
        format!("{path}/")
    }
}

/// `text` with every comment and the contents of every string and character
/// literal blanked (spaces; line breaks kept), so offsets agree with `text`
/// and a scan of code sees no text.
fn blank_literals(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = bytes.to_vec();
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for b in &mut out[from.min(bytes.len())..to.min(bytes.len())] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    };
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < bytes.len() {
        let rest = &bytes[i..];
        if rest.starts_with(b"//") {
            let end = rest
                .iter()
                .position(|&b| b == b'\n')
                .map_or(bytes.len(), |p| i + p);
            blank(&mut out, i, end);
            i = end;
            continue;
        }
        if rest.starts_with(b"/*") {
            let (mut depth, mut j) = (0usize, i);
            while j < bytes.len() {
                if bytes[j..].starts_with(b"/*") {
                    depth += 1;
                    j += 2;
                } else if bytes[j..].starts_with(b"*/") {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j);
            i = j;
            continue;
        }
        let raw = if rest.starts_with(b"br") {
            Some(2)
        } else if rest.starts_with(b"r") {
            Some(1)
        } else {
            None
        };
        if let Some(skip) = raw.filter(|_| i == 0 || !ident(bytes[i - 1])) {
            let hashes = rest[skip..].iter().take_while(|&&b| b == b'#').count();
            if rest.get(skip + hashes) == Some(&b'"') {
                let start = i + skip + hashes + 1;
                let mut close = vec![b'"'];
                close.extend(std::iter::repeat_n(b'#', hashes));
                let end = bytes[start..]
                    .windows(close.len())
                    .position(|w| w == close.as_slice())
                    .map_or(bytes.len(), |p| start + p);
                blank(&mut out, start, end);
                i = end + close.len();
                continue;
            }
        }
        match bytes[i] {
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += if bytes[j] == b'\\' { 2 } else { 1 };
                }
                blank(&mut out, i + 1, j);
                i = j + 1;
                continue;
            }
            // A character literal; a lifetime is left alone.
            b'\'' if rest.get(1) == Some(&b'\\') => {
                let end = bytes
                    .get(i + 3..)
                    .and_then(|tail| tail.iter().position(|&b| b == b'\''))
                    .map_or(bytes.len(), |p| i + 3 + p);
                blank(&mut out, i + 1, end);
                i = end + 1;
                continue;
            }
            b'\'' => {
                if let Some(c) = text[i + 1..].chars().next() {
                    let after = i + 1 + c.len_utf8();
                    if bytes.get(after) == Some(&b'\'') {
                        blank(&mut out, i + 1, after);
                        i = after + 1;
                        continue;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    String::from_utf8(out).expect("only whole characters are blanked")
}

/// The end (one past the `}`) of the block that opens at `open` in blanked
/// code.
fn block_end(code: &str, open: usize) -> usize {
    let mut depth = 0usize;
    for (i, c) in code[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return open + i + 1;
                }
            }
            _ => {}
        }
    }
    code.len()
}

/// Where the block of the item whose keyword is at `at` in blanked code
/// opens: its first `{` outside brackets, unless a `;` ends it first (a
/// declaration without a body).
fn item_open(code: &str, at: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in code[at..].char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            '{' if depth == 0 => return Some(at + i),
            ';' if depth == 0 => return None,
            _ => {}
        }
    }
    None
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Each identifier of blanked `code`, with where it starts.
fn identifiers(code: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in code
        .char_indices()
        .chain(std::iter::once((code.len(), ' ')))
    {
        match (start, is_ident(c)) {
            (None, true) => start = Some(i),
            (Some(s), false) => {
                if !code[s..].starts_with(|c: char| c.is_ascii_digit()) {
                    out.push((s, &code[s..i]));
                }
                start = None;
            }
            _ => {}
        }
    }
    out
}

/// The text before `at`, without trailing whitespace.
fn before(code: &str, at: usize) -> &str {
    code[..at].trim_end()
}

/// The text from `at`, without leading whitespace.
fn after(code: &str, at: usize) -> &str {
    code[at..].trim_start()
}

/// Each name a `use` brings into scope in blanked `code`, with the path it
/// names (`use a::{b::{self, c as d}, e}`: `a::b` as `b`, `a::b::c` as `d`,
/// `a::e` as `e`; a glob as `*`).
fn imports_in(code: &str) -> Vec<(String, String)> {
    fn walk(prefix: &str, tree: &str, out: &mut Vec<(String, String)>) {
        let tree = tree.trim();
        if tree.is_empty() {
            return;
        }
        let join = |a: &str, b: &str| match (a.is_empty(), b.is_empty()) {
            (true, _) => b.to_string(),
            (_, true) => a.to_string(),
            _ => format!("{a}::{b}"),
        };
        if let (Some(open), Some(close)) = (tree.find('{'), tree.rfind('}')) {
            let base = join(prefix, tree[..open].trim().trim_end_matches("::").trim());
            let (mut depth, mut from) = (0usize, open + 1);
            for (i, c) in tree[open + 1..close].char_indices() {
                let i = open + 1 + i;
                match c {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    ',' if depth == 0 => {
                        walk(&base, &tree[from..i], out);
                        from = i + 1;
                    }
                    _ => {}
                }
            }
            walk(&base, &tree[from..close], out);
            return;
        }
        let (path, alias) = match tree.split_once(" as ") {
            Some((path, alias)) => (path.trim(), Some(alias.trim())),
            None => (tree, None),
        };
        let path: String = path.split_whitespace().collect();
        let (full, last) = if path == "self" {
            let last = prefix.rsplit("::").next().unwrap_or(prefix);
            (prefix.to_string(), last.to_string())
        } else {
            let last = path.rsplit("::").next().unwrap_or(&path);
            (join(prefix, &path), last.to_string())
        };
        out.push((full, alias.map_or(last, str::to_string)));
    }
    let mut out = Vec::new();
    for (at, word) in identifiers(code) {
        if word != "use" {
            continue;
        }
        let start = at + "use".len();
        if let Some(end) = code[start..].find(';') {
            walk("", &code[start..start + end], &mut out);
        }
    }
    out
}

/// A `fn` with a body in the code a guard reads: its file, name and span,
/// and the type whose `impl` (or the trait) holds it.
struct FnItem {
    file: String,
    name: String,
    span: (usize, usize),
    owner: Option<String>,
}

/// The code a reach is followed through: every source, blanked, with what
/// each imports and the modules it declares; its functions (and which by
/// name) and types; and the crate root's directory.
struct CodeIndex<'s> {
    sources: &'s BTreeMap<String, String>,
    blanked: BTreeMap<&'s str, String>,
    imports: BTreeMap<&'s str, Vec<(String, String)>>,
    modules: BTreeMap<&'s str, BTreeSet<String>>,
    fns: Vec<FnItem>,
    by_name: BTreeMap<String, Vec<usize>>,
    types: BTreeSet<String>,
    root: String,
}

impl<'s> CodeIndex<'s> {
    fn new(sources: &'s BTreeMap<String, String>) -> Self {
        let blanked: BTreeMap<&str, String> = sources
            .iter()
            .map(|(rel, code)| (rel.as_str(), blank_literals(code)))
            .collect();
        let mut fns = Vec::new();
        let mut types = BTreeSet::new();
        for (&file, code) in &blanked {
            // The blocks of `impl` and `trait` items, by the type they are of.
            let mut blocks: Vec<(usize, usize, String)> = Vec::new();
            let words = identifiers(code);
            for (k, &(at, word)) in words.iter().enumerate() {
                if matches!(word, "struct" | "enum" | "trait" | "type" | "union")
                    && let Some(&(_, name)) = words.get(k + 1)
                {
                    types.insert(name.to_string());
                }
                if word == "fn"
                    && let Some(&(name_at, name)) = words.get(k + 1)
                {
                    let rest = after(code, name_at + name.len());
                    if !(rest.starts_with('(') || rest.starts_with('<')) {
                        continue;
                    }
                    let Some(open) = item_open(code, at) else {
                        continue;
                    };
                    let span = (at, block_end(code, open));
                    let owner = blocks
                        .iter()
                        .rfind(|(s, e, _)| *s < at && at < *e)
                        .map(|(_, _, ty)| ty.clone());
                    fns.push(FnItem {
                        file: file.to_string(),
                        name: name.to_string(),
                        span,
                        owner,
                    });
                }
                // An item `impl` or `trait`, not `impl Trait` in a signature.
                let item = before(code, at).is_empty()
                    || before(code, at).ends_with(['}', ';', '{', ']'])
                    || ["pub", "unsafe", ")"]
                        .iter()
                        .any(|w| before(code, at).ends_with(*w));
                if !(matches!(word, "impl" | "trait") && item) {
                    continue;
                }
                let Some(open) = item_open(code, at) else {
                    continue;
                };
                let mut head = code[at + word.len()..open].trim();
                if word == "impl" && head.starts_with('<') {
                    let mut depth = 0usize;
                    for (i, c) in head.char_indices() {
                        match c {
                            '<' => depth += 1,
                            '>' => {
                                depth -= 1;
                                if depth == 0 {
                                    head = &head[i + 1..];
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let head = head.rsplit(" for ").next().unwrap_or(head);
                let head = head.split(" where ").next().unwrap_or(head);
                let head = head.split('<').next().unwrap_or(head);
                let owner = if word == "trait" {
                    identifiers(head).first().map(|(_, w)| w.to_string())
                } else {
                    identifiers(head).last().map(|(_, w)| w.to_string())
                };
                if let Some(owner) = owner {
                    blocks.push((at, block_end(code, open), owner));
                }
            }
        }
        let root = sources
            .keys()
            .filter_map(|rel| rel.strip_suffix("/lib.rs"))
            .min_by_key(|dir| dir.len())
            .unwrap_or("")
            .to_string();
        let imports = blanked
            .iter()
            .map(|(&file, code)| (file, imports_in(code)))
            .collect();
        let modules = blanked
            .iter()
            .map(|(&file, code)| {
                let words = identifiers(code);
                let declared = words
                    .windows(2)
                    .filter(|w| {
                        w[0].1 == "mod" && after(code, w[1].0 + w[1].1.len()).starts_with(';')
                    })
                    .map(|w| w[1].1.to_string())
                    .collect();
                (file, declared)
            })
            .collect();
        let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, f) in fns.iter().enumerate() {
            by_name.entry(f.name.clone()).or_default().push(i);
        }
        Self {
            sources,
            blanked,
            imports,
            modules,
            fns,
            by_name,
            types,
            root,
        }
    }

    /// The functions named `name`.
    fn named(&self, name: &str) -> &[usize] {
        self.by_name.get(name).map_or(&[], Vec::as_slice)
    }

    /// The module path of `file` under the crate root.
    fn module_of(&self, file: &str) -> Vec<String> {
        let rel = file
            .strip_prefix(&self.root)
            .unwrap_or(file)
            .trim_start_matches('/')
            .trim_end_matches(".rs");
        let mut segs: Vec<String> = rel.split('/').map(str::to_string).collect();
        if matches!(
            segs.last().map(String::as_str),
            Some("lib" | "main" | "mod")
        ) {
            segs.pop();
        }
        segs
    }

    /// The source file of module `segs`.
    fn file_of(&self, segs: &[String]) -> Option<&'s str> {
        let path = segs.join("/");
        let candidates = if segs.is_empty() {
            vec![format!("{}/lib.rs", self.root)]
        } else {
            vec![
                format!("{}/{path}.rs", self.root),
                format!("{}/{path}/mod.rs", self.root),
            ]
        };
        candidates
            .iter()
            .find_map(|c| self.sources.get_key_value(c).map(|(k, _)| k.as_str()))
    }

    /// The module `segs` names in `file`, when it is one of this crate's.
    fn module_path(&self, file: &str, segs: &[String]) -> Option<Vec<String>> {
        let mut base = self.module_of(file);
        let first = segs.first()?;
        match first.as_str() {
            "crate" => Some(segs[1..].to_vec()),
            "self" => Some([base, segs[1..].to_vec()].concat()),
            "super" => {
                let ups = segs.iter().take_while(|s| *s == "super").count();
                for _ in 0..ups {
                    base.pop();
                }
                Some([base, segs[ups..].to_vec()].concat())
            }
            m if self.modules[file].contains(m) => Some([base, segs.to_vec()].concat()),
            _ => None,
        }
    }

    fn free_fns(&self, file: &str, name: &str) -> Vec<usize> {
        self.named(name)
            .iter()
            .copied()
            .filter(|&i| self.fns[i].file == file && self.fns[i].owner.is_none())
            .collect()
    }

    /// The methods `name` of `owner` (of any type when `None`), in `file`
    /// (in any file when `None`).
    fn methods(&self, name: &str, owner: Option<&str>, file: Option<&str>) -> Vec<usize> {
        self.named(name)
            .iter()
            .copied()
            .filter(|&i| {
                let f = &self.fns[i];
                f.owner.is_some()
                    && owner.is_none_or(|o| f.owner.as_deref() == Some(o))
                    && file.is_none_or(|file| f.file == file)
            })
            .collect()
    }

    /// The functions `qualifier::name` can be, called in `file`.
    fn qualified(&self, file: &str, qualifier: &[String], name: &str) -> Vec<usize> {
        let Some(first) = qualifier.first() else {
            return self.bare(file, name);
        };
        if first == "Self" {
            return self.methods(name, None, Some(file));
        }
        if let Some(module) = self.module_path(file, qualifier) {
            if let Some(target) = self.file_of(&module) {
                return self.free_fns(target, name);
            }
            // A type's associated function (`crate::m::Type::f`).
            return match qualifier.last() {
                Some(ty) if self.types.contains(ty) => self.methods(name, Some(ty.as_str()), None),
                _ => Vec::new(),
            };
        }
        // A name `file` imports: a module of this crate, or a type.
        let mut out = Vec::new();
        for (path, alias) in &self.imports[file] {
            if alias == first {
                let path: Vec<String> = path.split("::").map(str::to_string).collect();
                if matches!(path[0].as_str(), "crate" | "self" | "super") {
                    out.extend(self.qualified(
                        file,
                        &[path, qualifier[1..].to_vec()].concat(),
                        name,
                    ));
                }
            }
        }
        if qualifier.len() == 1 && self.types.contains(first) {
            out.extend(self.methods(name, Some(first.as_str()), None));
        }
        out
    }

    /// The functions a bare `name` can be in `file`: its own, or one it
    /// imports.
    fn bare(&self, file: &str, name: &str) -> Vec<usize> {
        let own = self.free_fns(file, name);
        if !own.is_empty() {
            return own;
        }
        let mut out = Vec::new();
        for (path, alias) in &self.imports[file] {
            let mut segs: Vec<String> = path.split("::").map(str::to_string).collect();
            if alias == name {
                let last = segs.pop().unwrap_or_default();
                out.extend(self.qualified(file, &segs, &last));
            } else if alias == "*" {
                segs.pop();
                if let Some(target) = self
                    .module_path(file, &segs)
                    .and_then(|module| self.file_of(&module))
                {
                    out.extend(self.free_fns(target, name));
                }
            }
        }
        out
    }

    /// The functions of this crate that blanked `code` of `file` calls or
    /// names as a value. A method call (`.f(`) may be any method `f`.
    fn callees(&self, file: &str, code: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for (at, word) in identifiers(code) {
            let next = after(code, at + word.len());
            let prev = before(code, at);
            // A definition is no call.
            if prev
                .strip_suffix("fn")
                .is_some_and(|p| !p.ends_with(is_ident))
            {
                continue;
            }
            if next.starts_with('(') || next.starts_with("::<") {
                if prev.ends_with('.') {
                    out.extend(self.methods(word, None, None));
                } else if prev.ends_with("::") {
                    let mut qualifier = Vec::new();
                    let mut rest = prev;
                    while let Some(head) = rest.strip_suffix("::") {
                        let head = head.trim_end();
                        let from = head.rfind(|c: char| !is_ident(c)).map_or(0, |i| i + 1);
                        if from == head.len() {
                            break;
                        }
                        qualifier.insert(0, head[from..].to_string());
                        rest = head[..from].trim_end();
                    }
                    out.extend(self.qualified(file, &qualifier, word));
                } else {
                    out.extend(self.bare(file, word));
                }
            } else if (prev.ends_with('(') || prev.ends_with(','))
                && (next.starts_with(')') || next.starts_with(','))
            {
                out.extend(self.bare(file, word));
            }
        }
        out
    }

    /// What reaches a store from `start` (spans of files) and from every
    /// function of this crate it reaches: a [`STORE_READERS`] entry in its
    /// text, or a name its file imports from a store. Each once, by file,
    /// with the functions it was first reached by.
    fn store_reaches<'x>(
        &'x self,
        start: Vec<(&'x str, (usize, usize))>,
    ) -> Vec<(String, String, String)> {
        let mut out: BTreeMap<(String, String), String> = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut work: Vec<(&'x str, (usize, usize), String)> = start
            .into_iter()
            .map(|(f, s)| (f, s, String::new()))
            .collect();
        while let Some((file, (from, to), via)) = work.pop() {
            let raw = &self.sources[file][from..to];
            let code = &self.blanked[file][from..to];
            for reader in STORE_READERS {
                if raw.contains(reader) {
                    out.entry((file.to_string(), reader.to_string()))
                        .or_insert_with(|| via.clone());
                }
            }
            let words = identifiers(code);
            for (path, alias) in &self.imports[file] {
                let from_store = STORE_READERS
                    .iter()
                    .any(|r| (r.contains("::") || *r == "LineageDb") && path.contains(r));
                let named = alias == "*"
                    || words.iter().any(|&(at, word)| {
                        let prev = before(code, at);
                        word == alias && !prev.ends_with('.') && !prev.ends_with("::")
                    });
                if from_store && named {
                    out.entry((file.to_string(), format!("use {path}")))
                        .or_insert_with(|| via.clone());
                }
            }
            for i in self.callees(file, code) {
                if seen.insert(i) {
                    let f = &self.fns[i];
                    work.push((f.file.as_str(), f.span, format!("{via} -> fn {}", f.name)));
                }
            }
        }
        out.into_iter()
            .map(|((file, reader), via)| (file, reader, via))
            .collect()
    }
}

/// Every reach of a store from a route `class_of` classifies as reading no
/// tenant data, in `sources` (path, non-test code): from its handler, or,
/// when every route its module handles is so classified, from any of the
/// module's code; and from every function of the crate either calls or
/// names, by way of its file's names (its own functions, what it imports,
/// `crate::`, `super::` and `Self::` paths, a type's associated functions;
/// a method call may be any method of that name). A store is reached by a
/// [`STORE_READERS`] entry in the text, or by a name the file imports from a
/// store (`use blut::exp::view`, then `view::board(…)`).
fn store_reads(
    sources: &BTreeMap<String, String>,
    class_of: &dyn Fn(&str) -> Option<Class>,
) -> Vec<String> {
    store_reads_in(&CodeIndex::new(sources), class_of)
}

/// [`store_reads`] over the code `index` holds.
fn store_reads_in(index: &CodeIndex<'_>, class_of: &dyn Fn(&str) -> Option<Class>) -> Vec<String> {
    type Use = (String, String, Class);
    let sources = index.sources;
    let mut by_module: BTreeMap<String, Vec<Use>> = BTreeMap::new();
    for (rel, code) in sources {
        // The route table names its handlers from the crate root.
        let (from, registered) = if rel == ROUTE_TABLE {
            let root = format!("{}lib.rs", rel.trim_end_matches("routes.rs"));
            let mut registered = routes_with_handlers(code);
            registered.extend(table_routes_with_handlers(code));
            (root, registered)
        } else {
            (rel.clone(), routes_with_handlers(code))
        };
        for (route, handlers) in registered {
            let Some(class) = class_of(&route) else {
                continue;
            };
            for handler in handlers {
                let module = handler_module(sources, &from, &handler);
                let function = handler.rsplit("::").next().unwrap_or(&handler).to_string();
                by_module
                    .entry(module)
                    .or_default()
                    .push((route.clone(), function, class));
            }
        }
    }
    let mut problems = Vec::new();
    for (module, uses) in &by_module {
        let files: Vec<&str> = sources
            .keys()
            .filter(|rel| *rel == module || (module.ends_with('/') && rel.starts_with(module)))
            .map(String::as_str)
            .collect();
        // A workspace route reads no store either (O9).
        let storeless =
            |class: &Class| matches!(class, Class::NoTenantData(_) | Class::Workspace(_));
        let whole = uses.iter().all(|u| storeless(&u.2));
        for (route, function, class) in uses {
            if !storeless(class) {
                continue;
            }
            let start: Vec<(&str, (usize, usize))> = if whole {
                files.iter().map(|f| (*f, (0, sources[*f].len()))).collect()
            } else {
                index
                    .fns
                    .iter()
                    .filter(|f| {
                        f.owner.is_none() && f.name == *function && files.contains(&f.file.as_str())
                    })
                    .map(|f| (f.file.as_str(), f.span))
                    .collect()
            };
            if start.is_empty() {
                problems.push(format!("{route}: no fn {function} in {module}"));
                continue;
            }
            let what = if whole {
                format!("the module {module}")
            } else {
                format!("fn {function} in {module}")
            };
            for (file, reader, via) in index.store_reaches(start) {
                problems.push(format!(
                    "{route} is classified as reading no tenant data, but {what}{via} reaches \
                     a store ({reader}, in {file}): classify it as an export"
                ));
            }
        }
    }
    problems
}

/// G3: every web route classified as reading no tenant data reaches no
/// store, so one that starts serving tenant data fails here until it is
/// classified as an export, and so driven by the matrix.
#[test]
fn no_tenant_data_route_reaches_a_store() {
    let sources: BTreeMap<String, String> = sources()
        .iter()
        .filter(|s| s.rel.starts_with("crates/blut-web/src/"))
        .map(|s| (s.rel.clone(), s.code.clone()))
        .collect();
    let class_of = |route: &str| {
        WEB_ROUTES
            .iter()
            .find(|(r, _)| *r == route)
            .map(|(_, c)| *c)
    };
    let problems = store_reads(&sources, &class_of);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // The guard reads every route registration: the editor's package is
    // scanned whole, the dashboard shell by its handler.
    let editor = handler_module(&sources, "crates/blut-web/src/lib.rs", "gui::editor::page");
    assert_eq!(editor, "crates/blut-web/src/gui/editor/");
    assert!(sources.keys().any(|k| k.starts_with(&editor)));

    // Planted reaches are caught: a handler that reads the jobs in a module
    // with export routes, and a helper of a package whose every route reads
    // no tenant data.
    let class_of = |route: &str| match route {
        "/api/x" => Some(Class::Export(ExportSurface::WebJobs)),
        _ => Some(Class::NoTenantData("planted")),
    };
    let planted = |shell: &str, helper: &str| {
        BTreeMap::from([
            (
                "s/lib.rs".to_string(),
                format!(
                    "fn router() {{ x.route(\"/api/x\", get(x)).route(\"/\", get(shell))\
                     .route(\"/api/p\", post(pkg::open)) }}\n\
                     fn x() {{ blut::jobs::list_jobs() }}\nfn shell() {{ {shell} }}\n"
                ),
            ),
            (
                "s/pkg/mod.rs".to_string(),
                "pub fn open() { help() }\n".to_string(),
            ),
            (
                "s/pkg/help.rs".to_string(),
                format!("fn help() {{ {helper} }}\n"),
            ),
        ])
    };
    assert!(store_reads(&planted("PAGE.respond()", "parse()"), &class_of).is_empty());
    assert_eq!(
        store_reads(&planted("blut::jobs::list_jobs()", "parse()"), &class_of).len(),
        1
    );
    assert_eq!(
        store_reads(&planted("PAGE.respond()", "LineageDb::open()"), &class_of).len(),
        1
    );

    // In a module with export routes the handler is followed: a store
    // reached by a name the module imports, by a helper of the module, of
    // another file or of a type, by a method, or by a function passed as a
    // value, is caught; text that only mentions one is not.
    let mixed = |shell: &str| {
        let sources = BTreeMap::from([
            (
                "s/lib.rs".to_string(),
                format!(
                    "use blut::exp::view;\nuse crate::other::deep as deeper;\nmod other;\n\
                     fn router() {{ x.route(\"/api/x\", get(x)).route(\"/\", get(shell)) }}\n\
                     fn x() {{ view::board() }}\nfn shell() {{ {shell} }}\n\
                     fn helper() {{ blut::jobs::list_jobs() }}\nstruct State;\n\
                     impl State {{ fn read(&self) {{ LineageDb::open() }} \
                     fn load() {{ blut::queue::read() }} }}\n"
                ),
            ),
            (
                "s/other.rs".to_string(),
                "pub fn deep() { blut::run_ledger::read() }\n".to_string(),
            ),
        ]);
        store_reads(&sources, &class_of)
    };
    for shell in [
        "PAGE.respond()",
        "let s = \"view::board() helper()\"; s.len()",
        "/* helper() */ PAGE.respond()",
        "x.view + y::view",
    ] {
        assert!(mixed(shell).is_empty(), "{shell}: {:?}", mixed(shell));
    }
    for shell in [
        "view::board()",
        "helper()",
        "crate::other::deep()",
        "other::deep()",
        "deeper()",
        "STATE.read()",
        "State::load()",
        "Some(1).map(helper)",
    ] {
        let problems = mixed(shell);
        assert!(
            problems.iter().any(|p| p.starts_with("/ is classified")),
            "{shell}: {problems:?}"
        );
    }

    // Every route the registry classifies as an export reaches a store:
    // classified as reading no tenant data instead, each fails here. The
    // routes that only refuse until their typed forms land reach none.
    let registered: Vec<String> = self::sources()
        .iter()
        .filter(|s| s.rel.starts_with("crates/blut-web/src/"))
        .flat_map(registered_routes)
        .collect();
    let index = CodeIndex::new(&sources);
    let mut exports = 0;
    let mut refusing = 0;
    for &(route, class) in WEB_ROUTES {
        if !matches!(class, Class::Export(_)) || !registered.iter().any(|r| r == route) {
            continue;
        }
        let reclassified = |r: &str| {
            if r == route {
                Some(Class::NoTenantData("planted"))
            } else {
                WEB_ROUTES.iter().find(|(x, _)| *x == r).map(|(_, c)| *c)
            }
        };
        let problems = store_reads_in(&index, &reclassified);
        let caught = problems
            .iter()
            .any(|p| p.starts_with(&format!("{route} is classified")));
        if REFUSING_EXPORTS.contains(&route) {
            assert!(
                !caught,
                "{route} reaches a store, so it no longer only refuses: take it out of \
                 REFUSING_EXPORTS, and the matrix shows what it serves"
            );
            refusing += 1;
            continue;
        }
        assert!(
            caught,
            "{route}, classified as reading no tenant data, passes: {problems:?}"
        );
        exports += 1;
    }
    assert_eq!(
        refusing,
        REFUSING_EXPORTS.len(),
        "a refusing route is not registered"
    );
    assert!(exports >= 9, "{exports} export routes");
}

/// The export routes that answer only the one fixed refusal until the
/// views' typed forms are wired in (docs/EXPORT_BOUNDARY.md §8; the
/// experiment and lineage views): each reaches no store.
const REFUSING_EXPORTS: &[&str] = &[
    "/api/lineage/graph/{hash}",
    "/api/lineage/card/{hash}",
    "/api/lineage/diff/{a}/{b}",
    "/api/exp",
    "/api/exp/{exp}",
    "/api/exp/{exp}/runs",
    "/api/exp/{exp}/arms/{arm}/curves",
    "/api/exp/{exp}/arms/{arm}/scorecard",
    "/api/exp/{exp}/verdicts",
];

/// The guard's code scan sees code, not text: comments and the contents of
/// string and character literals are blanked, offsets kept.
#[test]
fn the_code_scan_blanks_comments_and_literals() {
    let code = "fn f() { // helper()\n  let s = \"a(b)\"; let r = r#\"q\"(\"#; \
                let c = '{'; let e = '\\''; let l: &'static str = x; /* g() */ h() }";
    let blanked = blank_literals(code);
    assert_eq!(blanked.len(), code.len());
    for gone in ["helper", "a(b)", "q\"(", "'{'", "g()"] {
        assert!(!blanked.contains(gone), "{gone} in {blanked}");
    }
    for kept in ["fn f()", "let s", "'static", "h() }"] {
        assert!(blanked.contains(kept), "{kept} not in {blanked}");
    }
    assert_eq!(block_end(&blanked, blanked.find('{').unwrap()), code.len());
    assert_eq!(
        imports_in("use a::{b::{self, c as d}, e}; use crate::x::*;"),
        [
            ("a::b".to_string(), "b".to_string()),
            ("a::b::c".to_string(), "d".to_string()),
            ("a::e".to_string(), "e".to_string()),
            ("crate::x::*".to_string(), "*".to_string()),
        ]
    );
}

/// What an export may never call: the local views' walkers and their
/// capability, the run diff, the raw tenant marker, and JSON that is not a
/// typed form. Held for every web source, every cloud builder
/// (`src/export/cloud/`) and the CLI functions behind the export commands.
const LOCAL_WALKERS: &[&str] = &[
    "LocalOnly",
    "box_owner",
    "graph_upstream",
    "model_card",
    "run_diff",
    "compare_latest",
    "jobs::read_tenant",
    "json_out::emit",
    "json_out::emit_list",
    "export_withholds",
    "exportable_job_dir",
];

/// The unfiltered lineage readers: a cloud builder reads with them and
/// admits each row as it reads it (`src/export/cloud`), so only the web
/// sources and the CLI export functions are held to these.
const RAW_READERS: &[&str] = &[
    "consumers_of",
    "producing_stage",
    "inputs_for_output",
    "find_artifacts",
    "get_run",
    "all_runs",
    "input_hashes_for_run",
];

/// The functions behind every export command, by file: what the bypass scan
/// reads.
const EXPORT_FUNCTIONS: &[(&str, &[&str])] = &[
    (
        "src/cli/lineage.rs",
        &[
            "export_stores",
            "run_lineage_graph",
            "run_lineage_card",
            "run_lineage_trace",
        ],
    ),
    ("src/cli/dataset_cmd.rs", &["run_catalog_search_cloud"]),
    ("src/cli/exp/alias.rs", &["run_card"]),
    (
        "src/exp/champion.rs",
        &["card", "find_exported", "card_experiment"],
    ),
];

/// The function `name` of `ast`, at any depth (a free function, or a
/// method of an `impl`).
fn find_fn(items: &[syn::Item], name: &str, code: &str) -> Option<Uses> {
    for item in items {
        match item {
            syn::Item::Fn(f) if f.sig.ident == name => {
                let file = syn::File {
                    shebang: None,
                    attrs: Vec::new(),
                    items: vec![syn::Item::Fn(f.clone())],
                };
                return Some(Uses::of(&file, code));
            }
            syn::Item::Impl(i) => {
                for ii in &i.items {
                    if let syn::ImplItem::Fn(f) = ii
                        && f.sig.ident == name
                    {
                        let file = syn::File {
                            shebang: None,
                            attrs: Vec::new(),
                            items: vec![syn::Item::Fn(syn::ItemFn {
                                attrs: Vec::new(),
                                vis: syn::Visibility::Inherited,
                                sig: f.sig.clone(),
                                block: Box::new(f.block.clone()),
                            })],
                        };
                        return Some(Uses::of(&file, code));
                    }
                }
            }
            syn::Item::Mod(m) => {
                if let Some((_, inner)) = &m.content
                    && let Some(found) = find_fn(inner, name, code)
                {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

/// What of `forbidden` the code `uses` holds calls or names.
fn bypasses(uses: &Uses, forbidden: &[&str]) -> Vec<String> {
    forbidden
        .iter()
        .filter(|f| uses.calls_fn(f) || uses.names(f))
        .map(|f| f.to_string())
        .collect()
}

/// Where `all` bypasses the boundary.
fn bypass_problems(all: &[Source]) -> Vec<String> {
    let mut problems = Vec::new();
    for src in all {
        let forbidden: Vec<&str> = if src.rel.starts_with("crates/blut-web/src/") {
            LOCAL_WALKERS.iter().chain(RAW_READERS).copied().collect()
        } else if src.rel.starts_with("src/export/cloud/") {
            LOCAL_WALKERS.to_vec()
        } else {
            continue;
        };
        for call in bypasses(&src.uses, &forbidden) {
            problems.push(format!("{}: {call}", src.rel));
        }
    }
    problems
}

/// Where the CLI functions behind the export commands ([`EXPORT_FUNCTIONS`]),
/// read from `all`, bypass the boundary.
fn export_fn_problems(all: &[Source]) -> Vec<String> {
    let mut problems = Vec::new();
    for (file, functions) in EXPORT_FUNCTIONS {
        let src = all
            .iter()
            .find(|s| s.rel == *file)
            .unwrap_or_else(|| panic!("{file} is not a source"));
        for function in *functions {
            let uses = find_fn(&src.ast.items, function, &src.code)
                .unwrap_or_else(|| panic!("{file}: no fn {function}"));
            let forbidden: Vec<&str> = LOCAL_WALKERS.iter().chain(RAW_READERS).copied().collect();
            for call in bypasses(&uses, &forbidden) {
                problems.push(format!("{file} fn {function}: {call}"));
            }
        }
    }
    problems
}

/// The export code (every web source, every cloud builder, the CLI
/// functions behind the export commands) never calls a local walker, and
/// the web and CLI export code never reads the index unfiltered.
#[test]
fn export_code_never_bypasses_the_boundary() {
    let all = sources();
    let mut problems = bypass_problems(&all);
    problems.extend(export_fn_problems(&all));
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // Every export command's function is scanned.
    for (command, class) in CLI_COMMANDS {
        if matches!(class, Class::Export(_)) {
            let entry = match *command {
                "lineage graph" => "run_lineage_graph",
                "lineage card" => "run_lineage_card",
                "lineage trace" => "run_lineage_trace",
                "dataset catalog search --cloud" => "run_catalog_search_cloud",
                "exp card" => "run_card",
                other => panic!("the export command `{other}`: name its function here"),
            };
            assert!(
                EXPORT_FUNCTIONS
                    .iter()
                    .any(|(_, functions)| functions.contains(&entry)),
                "`{command}`: scan {entry}"
            );
        }
    }
    // A cloud builder that calls a local walker, and a web handler that
    // reads the index unfiltered, are caught; a mention in a string is not.
    let builder = planted_source(
        "src/export/cloud/graph.rs",
        "fn build() { let g = db.graph_upstream(LocalOnly::box_owner(), h); }",
    );
    let handler = planted_source(
        "crates/blut-web/src/lib.rs",
        "fn h() { if x { db.get_run(j) } else { let s = \"db.get_run(j)\"; } }",
    );
    let quiet = planted_source(
        "crates/blut-web/src/x.rs",
        "fn h() { let s = \"LocalOnly\"; }",
    );
    let found = bypass_problems(&[builder, handler, quiet]);
    for want in [
        "src/export/cloud/graph.rs: LocalOnly",
        "src/export/cloud/graph.rs: graph_upstream",
        "crates/blut-web/src/lib.rs: get_run",
    ] {
        assert!(found.iter().any(|f| f == want), "{want} not in {found:?}");
    }
    assert!(
        !found
            .iter()
            .any(|f| f.starts_with("crates/blut-web/src/x.rs")),
        "{found:?}"
    );
}

/// The egress primitives `uses` holds, as `EGRESS` names them: the network
/// calls of the engine and the sidecars, each program `PROGRAMS` classifies
/// as sending work off the box, each off-box crate's client, and every
/// `Command::new` whose program is not a literal.
fn egress_in(uses: &Uses) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if uses.calls_fn("put_if_absent") {
        out.insert(".put_if_absent(".to_string());
    }
    for f in ["send_blob", "send_task", "with_remote_tier", "deliver"] {
        if uses.calls_fn(f) {
            out.insert(format!("{f}("));
        }
    }
    for name in [
        "CloudSubmitter",
        "Endpoint::client",
        "Endpoint::server",
        "Endpoint::new",
        "TcpStream::connect",
        "TcpStream::connect_timeout",
        "TcpSocket::new_v4",
        "TcpSocket::new_v6",
        "UdpSocket::bind",
    ] {
        if uses.names(name) {
            out.insert(name.to_string());
        }
    }
    for krate in OFF_BOX_CRATES {
        if uses.names_crate(krate) {
            out.insert(format!("{krate}::"));
        }
    }
    for program in &uses.commands {
        match program.strip_prefix('"').and_then(|p| p.strip_suffix('"')) {
            Some(literal) => {
                if PROGRAMS
                    .iter()
                    .any(|(p, c)| *p == literal && matches!(c, Class::Custody(_)))
                {
                    out.insert(format!("Command::new({program})"));
                }
            }
            None => {
                out.insert(format!("Command::new({program})"));
            }
        }
    }
    out
}

/// The off-box crates a source may name only in a file `EGRESS` lists
/// (`<crate>::`): the clients clippy.toml's `disallowed-methods` hold to the
/// same files.
const OFF_BOX_CRATES: &[&str] = &[
    "reqwest",
    "lettre",
    "object_store::aws",
    "hyper_util::client",
    "kube",
];

/// The off-box crates watched by their constructors (`Endpoint::client`,
/// `Endpoint::server`, `Endpoint::new`): a QUIC connection exists only from
/// an endpoint, so the files that build one are where the p2p mesh leaves
/// the box, and naming quinn's connection types elsewhere is not.
const ENDPOINT_CRATES: &[&str] = &["quinn"];

/// Each (file, primitive) of `all` that `EGRESS` does not list, and each
/// row of `EGRESS` that names no call.
fn egress_problems(all: &[Source]) -> Vec<String> {
    let mut found = Vec::new();
    for src in all {
        for primitive in egress_in(&src.uses) {
            found.push((src.rel.clone(), primitive));
        }
    }
    let listed: Vec<(String, String)> = EGRESS
        .iter()
        .map(|(f, p, _)| (f.to_string(), p.to_string()))
        .collect();
    let mut problems: Vec<String> = found
        .iter()
        .filter(|f| !listed.contains(f))
        .map(|(f, p)| format!("classify ({f:?}, {p:?}) in EGRESS"))
        .collect();
    let scanned: BTreeSet<&str> = all.iter().map(|s| s.rel.as_str()).collect();
    problems.extend(
        listed
            .iter()
            .filter(|l| scanned.contains(l.0.as_str()) && !found.contains(l))
            .map(|(f, p)| format!("EGRESS names ({f:?}, {p:?}), which is not called")),
    );
    problems
}

/// Every egress primitive of the engine and the sidecars is classified in
/// `EGRESS`, and every entry still names a call.
#[test]
fn every_egress_primitive_is_classified() {
    let all = sources();
    let problems = egress_problems(&all);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // Every row names a file that is scanned.
    for (file, _, _) in EGRESS {
        assert!(
            all.iter().any(|s| s.rel == *file),
            "EGRESS names {file}, which is no source"
        );
    }
}

/// The programs `all` runs by a literal name that `PROGRAMS` does not
/// classify, and each entry of `PROGRAMS` that is never run.
fn program_problems(all: &[Source]) -> Vec<String> {
    let mut found = BTreeSet::new();
    for src in all {
        for program in &src.uses.commands {
            if let Some(literal) = program.strip_prefix('"').and_then(|p| p.strip_suffix('"')) {
                found.insert(literal.to_string());
            }
        }
    }
    let listed: Vec<&str> = PROGRAMS.iter().map(|(p, _)| *p).collect();
    let mut problems: Vec<String> = found
        .iter()
        .filter(|p| !listed.contains(&p.as_str()))
        .map(|p| format!("classify the program {p:?} in PROGRAMS"))
        .collect();
    problems.extend(
        listed
            .iter()
            .filter(|p| !found.contains(**p))
            .map(|p| format!("PROGRAMS names {p:?}, which is never run")),
    );
    problems
}

/// Every program the engine and the sidecars run by name is classified in
/// `PROGRAMS` (one that sends work off the box is egress), and every entry
/// still names a program run.
#[test]
fn every_program_is_classified() {
    let problems = program_problems(&sources());
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    let plant = planted_source(
        "src/x.rs",
        "use clap::Command;\nfn f() { std::process::Command::new(\"scp\").arg(y); Command::new(\"sweep\"); }",
    );
    assert_eq!(plant.uses.commands, ["\"scp\"".to_string()]);
}

/// `Open<K>` is minted only by `export::admit` (its fields are private to
/// `src/export/token.rs`, which defines `mint`), and the test-only minting
/// helpers are called by no shipped code.
#[test]
fn only_the_boundary_mints_an_open_id() {
    let all = sources();
    let minting: Vec<&str> = all
        .iter()
        .filter(|s| s.uses.calls.iter().any(|c| c.ends_with("Open::mint")))
        .map(|s| s.rel.as_str())
        .collect();
    assert_eq!(minting, ["src/export/admit.rs"]);
    for src in &all {
        for helper in ["mint_unjudged", "admit_unjudged"] {
            assert!(
                !src.uses.calls.iter().any(|c| c.ends_with(helper)),
                "{} calls {helper}",
                src.rel
            );
        }
    }
}

/// G13, G14: the route, program and egress scans see code wherever it is:
/// a route, a `Command::new("rsync")` and an S3 put planted after an
/// item-level `#[cfg(test)]`, and in a file whose path holds `test`, are
/// each caught; what is inside the test item is not.
#[test]
fn guards_skip_only_cfg_test_items() {
    let text = "use axum::Router;\n\
        #[cfg(test)]\nmod tests {\n    fn t() { std::process::Command::new(\"scp\"); x.route(\"/api/in-test\", get(h)); }\n}\n\
        #[cfg(all(test, unix))]\nfn also_test() { std::process::Command::new(\"ssh\"); }\n\
        pub fn router() -> Router { Router::new().route(\"/api/planted\", get(crate::h)) }\n\
        fn sync() { let _ = std::process::Command::new(\"rsync\").status(); }\n\
        impl S {\n    #[cfg(test)]\n    fn t() {}\n    async fn put(&self) {\n        \
        let s3 = object_store::aws::AmazonS3Builder::new().build().unwrap();\n        \
        s3.put(&self.path, self.bytes.clone().into()).await.unwrap();\n    }\n}\n";
    let web = planted_source("crates/blut-web/src/attestation.rs", text);
    let engine = planted_source("src/latest_test_helpers.rs", text);
    // The test items are blanked, the rest kept, line for line.
    assert_eq!(web.code.lines().count(), text.lines().count());
    assert!(!web.code.contains("in-test") && !web.code.contains("\"ssh\""));
    assert!(web.code.contains("/api/planted") && web.code.contains("\"rsync\""));
    assert_eq!(web.uses.commands, ["\"rsync\"".to_string()]);
    // The route outside the table is caught.
    let routes = route_problems(std::slice::from_ref(&web));
    assert!(
        routes
            .iter()
            .any(|p| p == "classify /api/planted in WEB_ROUTES"),
        "{routes:?}"
    );
    assert!(!routes.iter().any(|p| p.contains("in-test")), "{routes:?}");
    // The program nobody classified, and the S3 client in a file EGRESS does
    // not list.
    let programs = program_problems(std::slice::from_ref(&engine));
    assert!(
        programs
            .iter()
            .any(|p| p == "classify the program \"rsync\" in PROGRAMS"),
        "{programs:?}"
    );
    assert!(
        !programs
            .iter()
            .any(|p| p.contains("\"scp\"") || p.contains("\"ssh\""))
    );
    let egress = egress_problems(std::slice::from_ref(&engine));
    assert!(
        egress
            .iter()
            .any(|p| p.contains("src/latest_test_helpers.rs") && p.contains("object_store::aws::")),
        "{egress:?}"
    );
    // A module file declared under `#[cfg(test)]` is test code; the same
    // file declared without it is not, nor one declared both ways.
    let lib = syn::parse_file(
        "#[cfg(test)]\nmod tests;\nmod shipped;\n\
         #[cfg(test)]\nmod both;\n#[cfg(not(test))]\nmod both;\n",
    )
    .unwrap();
    let skipped = test_modules(Path::new("/x/src/lib.rs"), &lib);
    assert!(skipped.contains(&PathBuf::from("/x/src/tests.rs")));
    for shipped in ["/x/src/shipped.rs", "/x/src/both.rs", "/x/src/both"] {
        assert!(!skipped.contains(&PathBuf::from(shipped)), "{skipped:?}");
    }
}

/// G13, G14: the program, egress and local-view scans see the code a macro
/// holds (`vec![…]`, `tokio::select! { … }`, `dbg!(…)`), however it is
/// written, and each socket constructor that dials out.
#[test]
fn guards_see_code_inside_macros_and_every_socket() {
    let text = "fn sync() { let _ = vec![std::process::Command::new(\"rsync\").status()]; }\n\
        async fn put() {\n    tokio::select! {\n        \
        _ = async { object_store::aws::AmazonS3Builder::new().build() } => {}\n    }\n}\n\
        fn dial(a: &std::net::SocketAddr) {\n    \
        let _ = std::net::TcpStream::connect_timeout(a, std::time::Duration::ZERO);\n    \
        let _ = tokio::net::TcpSocket::new_v4();\n}\n\
        macro_rules! dial6 { () => { tokio::net::TcpSocket::new_v6() }; }\n";
    let engine = planted_source("src/latest_macro_helpers.rs", text);
    assert_eq!(engine.uses.commands, ["\"rsync\"".to_string()]);
    let programs = program_problems(std::slice::from_ref(&engine));
    assert!(
        programs
            .iter()
            .any(|p| p == "classify the program \"rsync\" in PROGRAMS"),
        "{programs:?}"
    );
    let egress = egress_problems(std::slice::from_ref(&engine));
    for primitive in [
        "object_store::aws::",
        "TcpStream::connect_timeout",
        "TcpSocket::new_v4",
        "TcpSocket::new_v6",
    ] {
        assert!(
            egress.iter().any(|p| p.contains(&format!("{primitive:?}"))),
            "{primitive} not in {egress:?}"
        );
    }
    // The constructors clippy.toml cannot name (a trait impl's `default`)
    // and those it names, each in a file EGRESS does not list.
    for (n, call) in [
        "reqwest::Client::default()",
        "reqwest::blocking::Client::default()",
        "reqwest::ClientBuilder::new()",
        "object_store::aws::AmazonS3Builder::default()",
        "lettre::AsyncSmtpTransport::<E>::relay(h)",
        "hyper_util::client::legacy::Builder::new(e)",
    ]
    .into_iter()
    .enumerate()
    {
        let rel = format!("src/latest_client_{n}.rs");
        let plant = planted_source(&rel, &format!("fn c() {{ let _ = {call}; }}"));
        assert!(
            egress_problems(std::slice::from_ref(&plant))
                .iter()
                .any(|p| p.contains(&rel)),
            "{call} is not egress"
        );
    }
    let imported = planted_source(
        "src/latest_client_imported.rs",
        "use reqwest::blocking::Client;\nfn c() { let _ = Client::default(); }",
    );
    assert!(
        egress_problems(std::slice::from_ref(&imported))
            .iter()
            .any(|p| p.contains("reqwest::")),
        "an imported client is not egress"
    );
    let builder = planted_source(
        "src/export/cloud/trace.rs",
        "fn build() { dbg!(db.graph_upstream(LocalOnly::box_owner(), h)); }",
    );
    let found = bypass_problems(std::slice::from_ref(&builder));
    for want in [
        "src/export/cloud/trace.rs: LocalOnly",
        "src/export/cloud/trace.rs: graph_upstream",
    ] {
        assert!(found.iter().any(|f| f == want), "{want} not in {found:?}");
    }
}

/// The TLS and QUIC stacks: a package that depends on one directly can open
/// an encrypted channel off the machine, so it is an off-box crate.
const TRANSPORT_ROOTS: &[&str] = &["rustls", "native-tls", "openssl", "quinn"];

/// The off-box crates that clippy.toml need not name: transports reached
/// only through a client it names (why).
const TRANSPORTS: &[(&str, &str)] = &[
    (
        "rustls",
        "the TLS stack under reqwest, quinn, kube and object_store",
    ),
    ("tokio-rustls", "rustls for tokio, under hyper-rustls"),
    (
        "hyper-rustls",
        "TLS for hyper, under reqwest, kube and object_store",
    ),
    (
        "rustls-platform-verifier",
        "the system's certificate check, under reqwest",
    ),
    (
        "quinn-proto",
        "QUIC's state machine, reached only through quinn::Endpoint",
    ),
    ("kube-client", "the client under kube::Client"),
];

/// Every workspace of the repository: the root's and each crate's own.
fn workspaces() -> Vec<PathBuf> {
    let mut out = vec![repo()];
    for entry in std::fs::read_dir(repo().join("crates")).unwrap().flatten() {
        let manifest = entry.path().join("Cargo.toml");
        if std::fs::read_to_string(&manifest)
            .is_ok_and(|t| t.lines().any(|l| l.trim() == "[workspace]"))
        {
            out.push(entry.path());
        }
    }
    out.sort();
    out
}

/// The paths the `disallowed-methods` of the clippy.toml `text` name (each
/// entry's `path = "…"`).
fn clippy_paths(text: &str) -> BTreeSet<String> {
    let list = text
        .split_once("disallowed-methods")
        .map_or("", |(_, rest)| {
            rest.split_once(']').map_or(rest, |(list, _)| list)
        });
    list.split("path = \"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .map(str::to_string)
        .collect()
}

/// The crates the `disallowed-methods` of the clippy.toml `text` name (the
/// first segment of each path, as a package name).
fn clippy_crates(text: &str) -> BTreeSet<String> {
    clippy_paths(text)
        .iter()
        .map(|path| path.split("::").next().unwrap().replace('_', "-"))
        .collect()
}

/// What `cargo metadata` resolves in `workspace`, every feature on: each
/// package's name, and the names of the off-box ones (not a member, and a
/// TLS or QUIC stack or a direct dependent of one). A name is spelled with
/// `-` for `_`, as cargo matches them (`object_store` is `object-store`).
fn resolved(workspace: &Path) -> (BTreeSet<String>, BTreeSet<String>) {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = std::process::Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--offline",
            "--all-features",
        ])
        .current_dir(workspace)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "cargo metadata in {}: {}",
        workspace.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let name_of: BTreeMap<&str, &str> = meta["packages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p["id"].as_str().unwrap(), p["name"].as_str().unwrap()))
        .collect();
    let local: BTreeSet<&str> = meta["packages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["source"].is_null())
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    let members: BTreeSet<&str> = meta["workspace_members"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m.as_str())
        .collect();
    let mut all = BTreeSet::new();
    let mut off_box = BTreeSet::new();
    for node in meta["resolve"]["nodes"].as_array().unwrap() {
        let id = node["id"].as_str().unwrap();
        let name = name_of[id];
        all.insert(name.replace('_', "-"));
        // A member, or a crate of this repository another workspace
        // depends on by path: its sources are scanned as code.
        if members.contains(id) || local.contains(id) {
            continue;
        }
        let deps = node["deps"].as_array().unwrap();
        if TRANSPORT_ROOTS.contains(&name)
            || deps
                .iter()
                .any(|d| TRANSPORT_ROOTS.contains(&name_of[d["pkg"].as_str().unwrap()]))
        {
            off_box.insert(name.replace('_', "-"));
        }
    }
    (all, off_box)
}

/// G14: clippy.toml's off-box clients match `cargo metadata` both ways:
/// every off-box crate any workspace resolves is named there or is a
/// transport of one that is, and every crate named there, and every
/// transport, is resolved. The web sidecar's own clippy.toml carries the
/// same entries, and the egress scan watches every named crate.
#[test]
fn egress_allowlist_matches_cargo_metadata_both_ways() {
    let root = std::fs::read_to_string(repo().join("clippy.toml")).unwrap();
    let named = clippy_crates(&root);
    let mut all = BTreeSet::new();
    let mut off_box = BTreeSet::new();
    for workspace in workspaces() {
        let (a, o) = resolved(&workspace);
        all.extend(a);
        off_box.extend(o);
    }
    let transports: BTreeSet<String> = TRANSPORTS.iter().map(|(c, _)| c.to_string()).collect();
    let unnamed = unclassified(&off_box, &named);
    assert!(
        unnamed.is_empty(),
        "off-box crates neither clippy.toml nor TRANSPORTS classifies: {unnamed:?}"
    );
    let stale: Vec<&String> = named.iter().filter(|c| !all.contains(*c)).collect();
    assert!(
        stale.is_empty(),
        "clippy.toml names crates no workspace resolves: {stale:?}"
    );
    let stale: Vec<&String> = transports
        .iter()
        .filter(|c| !off_box.contains(*c))
        .collect();
    assert!(
        stale.is_empty(),
        "TRANSPORTS names crates that are not off-box: {stale:?}"
    );
    // The web sidecar reads its own clippy.toml.
    let web = std::fs::read_to_string(repo().join("crates/blut-web/clippy.toml")).unwrap();
    let missing: Vec<String> = clippy_paths(&root)
        .difference(&clippy_paths(&web))
        .cloned()
        .collect();
    assert!(
        missing.is_empty(),
        "crates/blut-web/clippy.toml lacks {missing:?}"
    );
    // The egress scan watches each named crate.
    for krate in &named {
        let module = krate.replace('-', "_");
        assert!(
            ENDPOINT_CRATES.contains(&module.as_str())
                || OFF_BOX_CRATES
                    .iter()
                    .any(|c| c.split("::").next() == Some(module.as_str())),
            "the egress scan does not watch {krate}"
        );
    }
    // A planted off-box crate that clippy.toml does not name is caught, and
    // naming it there classifies it.
    let planted: BTreeSet<String> = off_box
        .iter()
        .cloned()
        .chain(["ureq".to_string()])
        .collect();
    assert_eq!(unclassified(&planted, &named), ["ureq"]);
    let mut renamed = named.clone();
    renamed.extend(clippy_crates(
        "disallowed-methods = [{ path = \"ureq::get\" }]\n",
    ));
    assert!(unclassified(&planted, &renamed).is_empty());
}

/// The off-box crates of `off_box` that neither clippy.toml (`named`) nor
/// [`TRANSPORTS`] classifies.
fn unclassified(off_box: &BTreeSet<String>, named: &BTreeSet<String>) -> Vec<String> {
    off_box
        .iter()
        .filter(|c| !named.contains(*c) && !TRANSPORTS.iter().any(|(t, _)| t == c))
        .cloned()
        .collect()
}

// ── launches ────────────────────────────────────────────────────────

/// Every form a launch's argument may name restricted data in, for a world
/// whose overlay is `ov` (built at `root`): each read kind (a record's path,
/// relative or not, its folder, its name and handle, a restricted job, its
/// output, a model of a restricted tenant) in each spelling, and references
/// no store knows (a hash, a job, a handle, a remote URL). Each must make
/// the launch refused.
fn launch_forms(ov: &Overlay, root: &Path) -> Vec<String> {
    let path = ov.paths[0].replace("<root>", &root.display().to_string());
    let relative = path
        .strip_prefix(&format!("{}/", root.display()))
        .unwrap()
        .to_string();
    let folder = Path::new(&path).parent().unwrap().display().to_string();
    let job = ov
        .words
        .iter()
        .find(|w| blut::export::looks_like_job_id(w))
        .unwrap()
        .clone();
    let hash = ov.hashes[0].clone();
    let record = ov
        .words
        .iter()
        .find(|w| w.starts_with("ward-record-"))
        .unwrap()
        .clone();
    let (model, tenant) = ov.models[0].clone();
    let mut forms = Vec::new();
    for p in [path.clone(), relative.clone(), folder.clone()] {
        forms.extend([
            p.clone(),
            format!("--data={p}"),
            format!("data:{p}"),
            format!("-i{p}"),
            format!("@{p}"),
            format!(
                "file://{}",
                if p.starts_with('/') {
                    p.clone()
                } else {
                    format!("{}/{p}", root.display())
                }
            ),
            format!(
                "{p}/../{}",
                Path::new(&p).file_name().unwrap().to_string_lossy()
            ),
            format!("{p} --and more"),
            format!("cd {p} && run"),
        ]);
    }
    forms.extend([
        format!("/{path}"),
        format!("file:{path}"),
        path.replace('/', "//"),
        format!(
            "{}%2F{}",
            folder,
            Path::new(&path).file_name().unwrap().to_string_lossy()
        ),
        record.clone(),
        format!("dataset://{record}"),
        format!("id-{record}"),
        job.clone(),
        format!("run://{job}"),
        format!("{job}/../x"),
        format!("x_{job}_y"),
        hash.clone(),
        hash.to_ascii_uppercase(),
        format!("sha256:{hash}"),
        format!("--init={hash}"),
        format!("model://{model}@{tenant}"),
        format!("{model}@{tenant}"),
        // No store knows these.
        hx("dead", '9'),
        old_job(999),
        format!("run://{}", old_job(998)),
        "dataset://no-such-record".to_string(),
        "model://no-such-model@research/dev".to_string(),
        "https://example.invalid/export".to_string(),
    ]);
    forms
}

/// G12: each launch surface of the web sidecar (`WebRun`, `WebPlanRun`) is
/// refused for every form and every unknown reference, before anything
/// starts; the CLI's is driven in `blut::cli::export_surface_tests`.
#[test]
fn every_launch_surface_refuses_every_form_and_an_unknown_reference() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("world");
    let w = World::new(&root);
    build_o(&w);
    let ov = build_restricted(&w, 0);
    w.seal();
    let forms = launch_forms(&ov, &root);
    let mut asks = Vec::new();
    for (i, form) in forms.iter().enumerate() {
        let args = serde_json::json!({ "data": form });
        asks.push((
            ExportSurface::WebRun,
            Ask::Web(
                "POST".into(),
                "/api/jobs".into(),
                Some(serde_json::json!({ "recipe": "demo", "args": args }).to_string()),
            ),
            Check::Refused,
        ));
        let name = format!("form-{i}.json");
        w.plan(&name, &gui_plan(args));
        asks.push((
            ExportSurface::WebPlanRun,
            Ask::Web(
                "POST".into(),
                "/api/plan/run".into(),
                Some(
                    serde_json::json!({ "path": name, "sha256": format!("<sha:{name}>"), "dry_run": true })
                        .to_string(),
                ),
            ),
            Check::Refused,
        ));
    }
    // Controls, after the forms: an open launch is accepted, and one that
    // only the CLI's own judgement refuses ([`CLI_REFUSES`]) is refused
    // with the same text as a launch the web refuses itself. Each starts
    // the CLI, with `--require-open`.
    let controls = [
        (serde_json::json!({ "lr": 2 }), true),
        (serde_json::json!({ "tag": CLI_REFUSES }), false),
    ];
    for (i, (args, _)) in controls.iter().enumerate() {
        asks.push((
            ExportSurface::WebRun,
            Ask::Web(
                "POST".into(),
                "/api/jobs".into(),
                Some(serde_json::json!({ "recipe": "demo", "args": args }).to_string()),
            ),
            Check::Invariant,
        ));
        let name = format!("control-{i}.json");
        w.plan(&name, &gui_plan(args.clone()));
        asks.push((
            ExportSurface::WebPlanRun,
            Ask::Web(
                "POST".into(),
                "/api/plan/run".into(),
                Some(
                    serde_json::json!({ "path": name, "sha256": format!("<sha:{name}>"), "dry_run": true })
                        .to_string(),
                ),
            ),
            Check::Invariant,
        ));
    }
    drop(w);
    // The exhaustive list of launch surfaces: a new one does not compile
    // until it is driven here or in the CLI's test.
    let driven = |s: ExportSurface| match s {
        ExportSurface::WebRun | ExportSurface::WebPlanRun => true,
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
        | ExportSurface::WebCost => false,
        // A change of the Computer page runs `host presence set|clear`
        // with a fixed argv (its duration and release checked, its reason
        // fixed text): it launches nothing and carries no word of the
        // caller's.
        ExportSurface::WebHostPresence => false,
        // Reads the outside jobs for the owner; launches nothing.
        ExportSurface::WebHostOutside => false,
    };
    assert_eq!(EXPORT_SURFACES.iter().filter(|s| driven(**s)).count(), 2);
    let answers = ask_world(&root, &asks);
    assert_eq!(answers.len(), 2 * forms.len() + 2 * controls.len());
    let (refusals, answered) = answers.split_at(2 * forms.len());
    let refused = |a: &Answer| a.out.trim_end() == LAUNCH_REFUSAL;
    let not_refused: Vec<String> = refusals
        .iter()
        .zip(&forms.iter().flat_map(|f| [f, f]).collect::<Vec<_>>())
        .filter(|(a, _)| !refused(a))
        .map(|(a, form)| format!("{} {form:?}: {}", a.surface, a.raw))
        .collect();
    assert!(
        not_refused.is_empty(),
        "{} of {} launches were not refused with the refusal's text:\n{}",
        not_refused.len(),
        refusals.len(),
        not_refused.join("\n")
    );
    assert!(forms.len() >= 40, "{} forms", forms.len());
    for (pair, (args, open)) in answered.chunks(2).zip(&controls) {
        let [run, plan] = pair else { unreachable!() };
        if *open {
            assert!(run.raw.starts_with("202 "), "{args}: {}", run.raw);
            assert!(plan.raw.starts_with("200 "), "{args}: {}", plan.raw);
        } else {
            assert!(refused(run), "{args}: {}", run.raw);
            assert!(refused(plan), "{args}: {}", plan.raw);
        }
    }
    // The CLI started for the controls alone, each time with
    // `--require-open`: no refused form reached it.
    let launches = cli_launches(&root);
    assert_eq!(launches.len(), 2 * controls.len(), "{launches:?}");
    for launch in &launches {
        assert!(
            launch.iter().any(|a| a == "--require-open"),
            "the CLI was started without --require-open: {launch:?}"
        );
    }
}

// ── findings ────────────────────────────────────────────────────────

/// Each finding of the export reviews (E1-E14, G1-G21, X1-X40, and the
/// allowlist's repair round R1.1-R1.11), with the
/// tests that prove it closed, or the owner decision it waits on
/// (`O6:`, `O9:`; docs/EXPORT_BOUNDARY.md §13.2).
const FINDINGS: &[(&str, &[&str])] = &[
    (
        "E1",
        &[
            "queue_holds_are_typed_and_name_no_rival_project",
            "status_lines_leave_only_as_export_lines",
        ],
    ),
    (
        "E2",
        &["e2_relative_dot_tilde_file_urls_and_handles_resolve"],
    ),
    (
        "E3",
        &[
            "cache_hit_rows_never_make_content_open",
            "an_unknown_file_list_is_neither_content_open_nor_nameable",
        ],
    ),
    (
        "E4",
        &[
            "an_export_shows_no_verdict_against_a_withheld_champion",
            "exp_routes_serve_only_typed_forms",
        ],
    ),
    (
        "E5",
        &["one_marker_classifier", "the_registry_asks_this_classifier"],
    ),
    (
        "E6",
        &[
            "every_path_that_mints_a_job_writes_a_v2_record",
            "of_record_in_each_sidecar",
        ],
    ),
    ("E7", &["scorecard_diff_clears_a_withheld_side"]),
    (
        "E8",
        &["board_leaves_out_a_trial_with_a_withheld_job_before_any_count_or_sum"],
    ),
    (
        "E9",
        &["e9_paths_with_spaces_equals_colons_parens_and_double_slash"],
    ),
    (
        "E10",
        &[
            "a_recipe_launch_records_the_custody_of_every_node_argument",
            "a_plan_gives_every_node_and_template_its_origin",
        ],
    ),
    ("E11", &["redact_rs_and_visibility_export_are_gone"]),
    (
        "E12",
        &[
            "a_status_names_only_an_admitted_job_and_no_line",
            "plan_run_status_has_no_log_tail",
        ],
    ),
    (
        "E13",
        &[
            "a_launch_that_reads_restricted_data_is_refused_before_anything_starts",
            "plan_run_is_judged_in_the_workspace",
        ],
    ),
    ("E14", &["a_marker_only_in_a_map_template_is_restricted"]),
    (
        "G1",
        &[
            "g1_delimiters_file_urls_glued_flags_and_relative_paths",
            "a_glob_or_dots_into_a_clinical_folder_restricts_a_launch",
        ],
    ),
    (
        "G2",
        &[
            "sla_lines_leave_typed_and_only_for_admitted_jobs",
            "an_sla_notice_is_typed_and_carries_no_summary",
        ],
    ),
    (
        "G3",
        &[
            "O9: the plan-file and editor routes are local on a loopback bind; under --allow-remote-gui each answer is judged",
            "remote_gui_workspace_answers_are_judged",
            "remote_gui_comfy_import_is_judged",
            "no_tenant_data_route_reaches_a_store",
        ],
    ),
    ("G4", &["a_job_without_a_v2_record_is_withheld"]),
    (
        "G5",
        &["an_open_directory_record_holding_a_clinical_record_is_withheld"],
    ),
    ("G6", &["g6_glued_ids_long_hex_runs_and_prose_names"]),
    (
        "G7",
        &["board_leaves_out_a_trial_with_a_withheld_job_before_any_count_or_sum"],
    ),
    ("G8", &["of_record_in_each_sidecar"]),
    (
        "G9",
        &[
            "every_surface_answers_a_and_b_as_open_only_world_o",
            "the_run_diff_answers_a_and_b_as_world_o",
            "a_short_hex_token_answers_alike_whatever_restricted_data_it_begins",
        ],
    ),
    (
        "G10",
        &[
            "every_surface_answers_a_and_b_as_open_only_world_o",
            "cost_sums_admitted_rows_only",
        ],
    ),
    (
        "G11",
        &[
            "O6: pool `used` counts shown jobs only; if the owner keeps D7, that one aggregate is the only allowed difference from world Ø",
            "every_surface_answers_a_and_b_as_open_only_world_o",
            "a_queue_carries_no_estimate",
            "pool_used_counts_shown_jobs_only",
            "the_queue_answers_as_if_the_withheld_jobs_were_not_there",
        ],
    ),
    (
        "G12",
        &[
            "every_launch_surface_refuses_every_form_and_an_unknown_reference",
            "post_jobs_passes_require_open_and_maps_the_refusal_to_403",
            "a_dry_run_calls_plan_run_dry_run_and_answers_with_its_end",
        ],
    ),
    (
        "G13",
        &[
            "guards_skip_only_cfg_test_items",
            "guards_see_code_inside_macros_and_every_socket",
            "every_route_comes_from_the_table",
            "the_scan_finds_router_code_wherever_it_is",
            "only_the_boundary_mints_an_open_id",
            "the_typed_emission_is_held_to_its_files",
        ],
    ),
    (
        "G14",
        &[
            "guards_skip_only_cfg_test_items",
            "guards_see_code_inside_macros_and_every_socket",
            "every_egress_primitive_is_classified",
            "egress_allowlist_matches_cargo_metadata_both_ways",
        ],
    ),
    (
        "G15",
        &["catalog_cloud_keeps_an_open_versions_name_when_a_sibling_is_withheld"],
    ),
    ("G16", &["a_catalog_entry_keeps_its_clinical_field"]),
    (
        "G17",
        &["an_exported_card_verifies_and_hashes_nothing_withheld"],
    ),
    (
        "G18",
        &["a_restricted_record_named_train_does_not_refuse_the_board"],
    ),
    (
        "G19",
        &["model_show_is_local_and_card_hash_is_none_on_refusal"],
    ),
    ("G20", &["every_launch_prints_its_verdict"]),
    (
        "G21",
        &["changelog_and_semver_records_cover_every_public_change"],
    ),
    ("X1", &["x1_raw_forms_and_no_dotdot_folding_across_words"]),
    (
        "X2",
        &["x2_x5_bare_and_flag_values_resolve_against_the_cwd"],
    ),
    ("X3", &["x3_x7_relative_dirs_inside_record_paths_normalise"]),
    (
        "X4",
        &["classify_source_and_resolve_uri_rederive_restriction"],
    ),
    (
        "X5",
        &["x2_x5_bare_and_flag_values_resolve_against_the_cwd"],
    ),
    (
        "X6",
        &[
            "hpo_choices_are_judged_in_trial_shape",
            "hpo_choices_take_the_trial_shape",
        ],
    ),
    ("X7", &["x3_x7_relative_dirs_inside_record_paths_normalise"]),
    ("X8", &["plan_run_is_judged_in_the_workspace"]),
    (
        "X9",
        &[
            "plan_run_status_has_no_log_tail",
            "a_status_names_only_an_admitted_job_and_no_line",
        ],
    ),
    (
        "X10",
        &["a_withheld_champion_eval_scorecard_and_its_verdicts_are_left_out"],
    ),
    ("X11", &["a_budget_refusal_is_fixed_text_with_no_amount"]),
    (
        "X12",
        &["a_record_below_min_accepted_judge_is_withheld_until_rejudged"],
    ),
    (
        "X13",
        &[
            "x13_every_handle_scheme_is_judged",
            "r12_x13_the_legacy_run_scheme_is_a_handle",
        ],
    ),
    ("X14", &["x14_file_urls_at_word_start_and_percent_forms"]),
    (
        "X15",
        &["classify_source_and_resolve_uri_rederive_restriction"],
    ),
    (
        "X16",
        &["x16_dotdot_after_a_symlink_takes_the_targets_parent"],
    ),
    ("X17", &["a_k8s_file_launch_persists_what_it_judged"]),
    ("X18", &["queue_holds_are_typed_and_name_no_rival_project"]),
    ("X19", &["redact_rs_and_visibility_export_are_gone"]),
    ("X20", &["redact_rs_and_visibility_export_are_gone"]),
    ("X21", &["queue_holds_are_typed_and_name_no_rival_project"]),
    (
        "X22",
        &["a_recipe_launch_records_the_custody_of_every_node_argument"],
    ),
    ("X23", &["a_job_without_a_v2_record_is_withheld"]),
    ("X24", &["a_marker_only_in_a_map_template_is_restricted"]),
    ("X25", &["x25_a_withheld_folder_left_by_dotdot_is_read"]),
    (
        "X26",
        &["an_open_directory_record_holding_a_clinical_record_is_withheld"],
    ),
    (
        "X27",
        &["x27_absent_paths_resolve_their_longest_existing_ancestor"],
    ),
    (
        "X28",
        &["x28_truncated_and_extended_prefixes_read_the_path"],
    ),
    (
        "X29",
        &[
            "a_clinical_copy_of_an_earlier_open_record_does_not_taint_it",
            "a_clinical_jobs_output_registered_twice_is_withheld",
        ],
    ),
    (
        "X30",
        &["a_spawned_subplan_naming_a_clinical_path_tightens_the_job"],
    ),
    ("X31", &["a_job_without_a_v2_record_is_withheld"]),
    ("X32", &["one_marker_classifier"]),
    ("X33", &["a_job_without_a_v2_record_is_withheld"]),
    (
        "X34",
        &[
            "x34_x40_tricks_around_ids_hashes_and_names_stay_restricted",
            "adversarial_strings_stay_withheld_in_every_cloud_view",
        ],
    ),
    (
        "X35",
        &[
            "x34_x40_tricks_around_ids_hashes_and_names_stay_restricted",
            "adversarial_strings_stay_withheld_in_every_cloud_view",
        ],
    ),
    (
        "X36",
        &[
            "x34_x40_tricks_around_ids_hashes_and_names_stay_restricted",
            "adversarial_strings_stay_withheld_in_every_cloud_view",
        ],
    ),
    (
        "X37",
        &[
            "x34_x40_tricks_around_ids_hashes_and_names_stay_restricted",
            "adversarial_strings_stay_withheld_in_every_cloud_view",
        ],
    ),
    ("X38", &["a_budget_refusal_is_fixed_text_with_no_amount"]),
    (
        "X39",
        &["an_export_leaves_out_a_verdict_drawn_from_a_withheld_trial"],
    ),
    (
        "X40",
        &[
            "x34_x40_tricks_around_ids_hashes_and_names_stay_restricted",
            "adversarial_strings_stay_withheld_in_every_cloud_view",
        ],
    ),
    (
        "R1.1",
        &["an_entry_whose_name_is_not_utf8_is_matched_by_a_glob_and_by_a_prefix"],
    ),
    (
        "R1.2",
        &[
            "a_remote_node_is_judged_against_this_hosts_stores",
            "a_worker_judges_the_work_against_its_own_stores",
        ],
    ),
    (
        "R1.3",
        &["a_model_registry_write_moves_the_launch_judges_epoch"],
    ),
    (
        "R1.4",
        &[
            "an_experiment_name_leaves_only_as_a_word_that_names_nothing_withheld",
            "the_experiment_label_is_judged_with_the_launch_options",
        ],
    ),
    (
        "R1.5",
        &["a_sink_that_moves_off_the_box_sends_nothing_it_held_while_local"],
    ),
    (
        "R1.6",
        &[
            "the_typed_emission_is_held_to_its_files",
            "a_class_is_serialized_by_hand_only_with_the_classes",
            "the_gatekeeper_checks_every_build",
        ],
    ),
    (
        "R1.7",
        &["a_runtime_tightening_sweeps_what_rests_on_the_job"],
    ),
    (
        "R1.8",
        &[
            "a_tightening_appended_while_a_rejudge_judges_stands",
            "an_open_rejudge_clears_only_the_tightenings_it_covers",
        ],
    ),
    (
        "R1.9",
        &[
            "the_sidecars_admit_only_the_jobs_the_last_sweep_covered",
            "a_line_of_a_job_no_sweep_covered_is_owed_until_one_does",
        ],
    ),
    (
        "R1.10",
        &[
            "a_registry_replaced_in_place_makes_the_next_sweep_full",
            "a_registry_restored_from_a_backup_makes_the_next_sweep_full",
        ],
    ),
    (
        "R1.11",
        &["a_new_judged_env_name_withholds_the_jobs_whose_environment_held_it"],
    ),
    (
        "R2.1",
        &[
            "a_command_node_expands_only_the_variables_it_is_handed",
            "a_command_node_gets_only_what_it_is_passed",
        ],
    ),
    (
        "R2.2",
        &["a_variable_a_command_node_binds_is_unjudgeable_in_any_field"],
    ),
    (
        "R2.3",
        &[
            "a_job_or_hash_prefix_the_cli_resolves_is_a_read",
            "job_id_prefixes_read_the_jobs_they_begin",
            "a_job_prefix_shorter_than_the_minutes_names_no_job",
        ],
    ),
    ("R2.4", &["a_token_reads_the_entries_it_cuts_short"]),
    (
        "R2.5",
        &[
            "O16: a remote launch naming withheld data is refused with the one fixed answer; the refusal tells its caller a word names withheld data",
        ],
    ),
    (
        "R2.6",
        &["an_unverified_webhook_request_learns_nothing_of_the_configuration"],
    ),
    (
        "R2.7",
        &[
            "a_cap_and_a_pool_capacity_count_no_withheld_use",
            "pool_used_counts_shown_jobs_only",
        ],
    ),
    ("R2.8", &["a_rendered_answer_is_checked_in_every_build"]),
    (
        "R2.9",
        &["a_registry_write_its_triggers_missed_makes_the_next_sweep_full"],
    ),
    (
        "R2.10",
        &[
            "O15: the 0.4.0-alpha.1 sidecars do not read custody.json; they are upgraded with the engine or stopped, not broken on purpose",
        ],
    ),
    (
        "R2.11",
        &[
            "a_failed_sweep_is_reported_in_notify",
            "a_failed_sweep_is_reported_in_track",
            "a_failed_sweep_is_reported_in_metrics",
        ],
    ),
    (
        "R2.12",
        &["opens_that_write_nothing_leave_the_validation_fresh"],
    ),
    (
        "R2.13",
        &[
            "O17: the quick sweep keeps no index between runs; a sweep the timeout kills is reported and its jobs stay held",
        ],
    ),
    (
        "R2.14",
        &["a_sweep_that_began_before_a_tightening_does_not_validate"],
    ),
];

/// Every finding is in [`FINDINGS`], once, and every test it names exists:
/// a `fn` of that name under a test attribute in some source of the
/// repository, or a unittest method `test_<name>` of a `tools/test_*.py`.
#[test]
fn every_finding_names_a_test_that_exists() {
    let mut want: Vec<String> = Vec::new();
    for (series, last) in [("E", 14), ("G", 21), ("X", 40), ("R1.", 11), ("R2.", 14)] {
        want.extend((1..=last).map(|n| format!("{series}{n}")));
    }
    let listed: Vec<&str> = FINDINGS.iter().map(|(id, _)| *id).collect();
    assert_eq!(listed, want, "list each finding once, in order");
    let mut files = Vec::new();
    for top in ["src", "tests", "crates"] {
        let dir = repo().join(top);
        let mut found = Vec::new();
        all_rust_files(&dir, &mut found);
        files.extend(found);
    }
    let text: String = files
        .iter()
        .map(|f| std::fs::read_to_string(f).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    let python: String = std::fs::read_dir(repo().join("tools"))
        .unwrap()
        .flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with("test_") && name.ends_with(".py")
        })
        .map(|e| std::fs::read_to_string(e.path()).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    let defined = |name: &str| {
        python.contains(&format!("    def test_{name}(self"))
            || text.match_indices(&format!("fn {name}(")).any(|(at, _)| {
                text[..at]
                    .rsplit("\n\n")
                    .next()
                    .is_some_and(|item| item.contains("test"))
            })
    };
    let mut missing = Vec::new();
    for (id, tests) in FINDINGS {
        assert!(!tests.is_empty(), "{id}: name a test or a decision");
        for test in *tests {
            if decision(test) {
                continue;
            }
            if !defined(test) {
                missing.push(format!("{id}: {test}"));
            }
        }
    }
    assert!(missing.is_empty(), "no such test: {missing:?}");
    // Only these wait on a decision (docs/EXPORT_BOUNDARY.md §13.2).
    let waiting: Vec<&str> = FINDINGS
        .iter()
        .filter(|(_, tests)| tests.iter().any(|t| decision(t)))
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(waiting, ["G3", "G11", "R2.5", "R2.10", "R2.13"]);
}

/// Whether a closure entry is an owner decision of §13.2 (`O<n>: ...`)
/// rather than a test's name.
fn decision(entry: &str) -> bool {
    entry
        .strip_prefix('O')
        .and_then(|rest| rest.split_once(": "))
        .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Every `.rs` file under `dir`, build output and version control left out.
fn all_rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                all_rust_files(&path, out);
            }
        } else if name.ends_with(".rs") {
            out.push(path);
        }
    }
}

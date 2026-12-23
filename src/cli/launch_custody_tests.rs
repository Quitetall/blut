// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A job-minting launch records its custody and every argument it judged
//! (docs/EXPORT_BOUNDARY.md, launch custody), and an export judges the run
//! by the same arguments. Each test drives a real launch, in a sandbox,
//! with a recipe whose only stage writes a marker file
//! ([`super::launcher_refusal_tests`]); `k8s` has its own, with a fake
//! kubectl (`k8s_run::custody_tests`).

use super::launcher_refusal_tests::{Sandbox, compile_probe, lock, registry};
use super::{Cli, Command, Parser};

/// A clinical record in this host's registry at `path`, which need not exist.
fn clinical_record(path: &std::path::Path) {
    let stores = crate::export::Stores::from_env().unwrap();
    std::fs::create_dir_all(stores.datasets.parent().unwrap()).unwrap();
    crate::datasets_db::add(
        &crate::datasets_db::open_at(&stores.datasets).unwrap(),
        &crate::datasets_db::DatasetRecord {
            id: "id-ward".into(),
            name: "ward".into(),
            kind: "edf".into(),
            source_path: path.to_path_buf(),
            sha256: "5".repeat(64),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: Some(r#"{"clinical":true}"#.into()),
        },
    )
    .unwrap();
}

/// What the job directory of `job` records of its launch: its custody
/// marker, the arguments its custody judged and its launch provenance; and
/// whether an export judges it clean, with its custody marker and then
/// without it (by its arguments alone).
struct Recorded {
    custody: String,
    judged: String,
    provenance: serde_json::Value,
    clean: bool,
    clean_by_arguments: bool,
}

fn recorded(job: &str) -> Recorded {
    let stores = crate::export::Stores::from_env().unwrap();
    let dir = stores.jobs.join(job);
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let custody = read(blut_types::trust::CUSTODY_MARKER);
    let judged = read(crate::jobs::LAUNCH_ARGS_FILE);
    let provenance = serde_json::from_str(&read("provenance.json")).unwrap();
    let clean = || {
        let db = match stores.open_lineage().unwrap() {
            Some(db) => db,
            None => crate::lineage_db::LineageDb::empty().unwrap(),
        };
        crate::export::ExportBoundary::open(&db, &stores)
            .unwrap()
            .allows(crate::export::Subject::Job(job))
            .unwrap()
    };
    let with_marker = clean();
    std::fs::remove_file(dir.join(blut_types::trust::CUSTODY_MARKER)).unwrap();
    Recorded {
        custody,
        judged,
        provenance,
        clean: with_marker,
        clean_by_arguments: clean(),
    }
}

/// E10: a recipe launch's custody judges each compiled node's args, not
/// only the recipe args (this recipe's are `{}`; its one node reads the
/// clinical record), and the job directory records what it judged, so an
/// export of the run withholds it by its arguments alone.
// The env lock must span the awaited launch: the launch reads these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn a_recipe_launch_records_the_custody_of_every_node_argument() {
    let _lock = lock();
    let sandbox = Sandbox::new();
    let ward = sandbox.dir.path().join("ward").join("rec.edf");
    clinical_record(&ward);
    let plan = compile_probe(serde_json::json!({ "marker": sandbox.marker(), "tag": ward }))
        .expect("the probe compiles");
    assert_eq!(plan.recipe_args(), &serde_json::json!({}));
    let job = super::recipe::launch_compiled_plan(
        &registry(),
        "launcher_probe",
        plan,
        None,
        None,
        false,
        crate::config::launcher::LaunchTarget::Local,
        None,
        false,
        false,
        crate::tenant::Tenant::default(),
        None,
        crate::cli::launch_options::LaunchOptions::default(),
    )
    .await
    .expect("the launch runs");
    let seen = recorded(&job);
    assert_eq!(
        seen.custody.trim(),
        "restricted",
        "the node's read is judged"
    );
    assert!(
        seen.judged.contains(&ward.display().to_string()),
        "{}",
        seen.judged
    );
    assert!(!seen.clean);
    assert!(
        !seen.clean_by_arguments,
        "an export reads what the custody judged"
    );
}

/// An `hpo` launch's custody judges its search space (a Choice naming the
/// clinical record, whichever value the one trial drew), records it with
/// its launch provenance (the folder relative paths name), and an export
/// of the search withholds it by its arguments alone.
// The env lock must span the awaited launch: the launch reads these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn an_hpo_launch_records_the_custody_of_its_search_space() {
    let _lock = lock();
    let sandbox = Sandbox::new();
    let ward = sandbox.dir.path().join("ward").join("rec.edf");
    clinical_record(&ward);
    let args = sandbox.args();
    let param = format!("tag=choice({},open)", ward.display());
    let argv = [
        "blut",
        "hpo",
        "run",
        "launcher_probe",
        "--args",
        args.as_str(),
        "--param",
        param.as_str(),
        "--metric",
        "loss",
        "--algo",
        "random",
        "--max-trials",
        "1",
        "--launcher",
        "local",
    ];
    let cmd = match Cli::try_parse_from(argv).expect("parse").command {
        Some(Command::Hpo { cmd }) => cmd,
        other => panic!("expected hpo, got {other:?}"),
    };
    // The probe reports no metric, which may fail the search after its
    // trial ran; what its launch recorded is what is asked here.
    let ran = super::run_hpo(&registry(), cmd).await;
    let jobs = crate::jobs::list_jobs().unwrap();
    assert_eq!(jobs.len(), 1, "one search, one job: {ran:?}");
    let seen = recorded(&jobs[0].id);
    assert_eq!(
        seen.custody.trim(),
        "restricted",
        "the search space is judged"
    );
    let judged: serde_json::Value = serde_json::from_str(&seen.judged).unwrap();
    let space = judged["args"]
        .as_array()
        .and_then(|all| all.iter().find(|args| args.get("dims").is_some()))
        .unwrap_or_else(|| panic!("the search space is recorded: {judged}"));
    assert!(
        space.to_string().contains(&ward.display().to_string()),
        "{space}"
    );
    let here = std::env::current_dir().unwrap();
    assert_eq!(
        seen.provenance["cwd"].as_str(),
        Some(here.to_str().unwrap()),
        "hpo records the folder its relative paths name"
    );
    assert!(!seen.clean);
    assert!(
        !seen.clean_by_arguments,
        "an export reads what the custody judged"
    );
}

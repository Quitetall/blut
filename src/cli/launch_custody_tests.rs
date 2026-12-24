// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A job-minting launch is judged once, before anything of it is written,
//! prints its verdict, and records its custody (`custody.json`) with every
//! input it judged (docs/EXPORT_BOUNDARY.md §4.1). Each test drives a real
//! launch, in a sandbox, with a recipe whose only stage writes a marker file
//! ([`super::launcher_refusal_tests`]) and a judge that holds the
//! sandbox's clinical folder Restricted; `k8s` has its own, with a fake
//! kubectl (`k8s_run::custody_tests`).

use super::launcher_refusal_tests::{Sandbox, compile_probe, lock, registry};
use super::{Cli, Command, Parser};
use blut_types::trust::VerdictWord;

/// A clinical path under the sandbox's clinical folder (the judge's rule).
fn clinical_path(sandbox: &Sandbox) -> std::path::PathBuf {
    sandbox.dir.path().join("ward7").join("rec.edf")
}

/// What the job directory of `job` records of its launch: its verdict, the
/// inputs it judged (as JSON text, each with its origin), and its launch
/// provenance.
struct Recorded {
    verdict: VerdictWord,
    inputs: String,
    origins: Vec<crate::custody::Origin>,
    provenance: serde_json::Value,
}

fn recorded(job: &str) -> Recorded {
    let dir = crate::paths::jobs_dir().unwrap().join(job);
    let record = crate::custody::record::read_record(&dir)
        .unwrap()
        .expect("the launch recorded its custody");
    let inputs = crate::custody::record::read_inputs(&dir, &record).unwrap();
    let provenance =
        serde_json::from_str(&std::fs::read_to_string(dir.join("provenance.json")).unwrap())
            .unwrap();
    Recorded {
        verdict: record.verdict,
        inputs: serde_json::to_string(&inputs.inputs).unwrap(),
        origins: inputs.inputs.iter().map(|e| e.origin.clone()).collect(),
        provenance,
    }
}

/// The probe plan's launch with `launch` options, on this machine.
async fn launch_probe(
    sandbox: &Sandbox,
    tag: &std::path::Path,
    launch: crate::cli::launch_options::LaunchOptions,
) -> anyhow::Result<String> {
    let plan = compile_probe(serde_json::json!({ "marker": sandbox.marker(), "tag": tag }))
        .expect("the probe compiles");
    assert_eq!(plan.recipe_args(), &serde_json::json!({}));
    super::recipe::launch_compiled_plan(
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
        launch,
    )
    .await
}

/// E10, X22: a launch's custody judges each compiled node's args, not only
/// the recipe args (this plan's are `{}`, as a `.star` recipe's may be; its
/// one node reads the clinical record), and the job directory records each
/// input with its origin before the run starts.
// The env lock must span the awaited launch: the launch reads these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn a_recipe_launch_records_the_custody_of_every_node_argument() {
    let _lock = lock();
    let sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    let ward = clinical_path(&sandbox);
    let job = launch_probe(
        &sandbox,
        &ward,
        crate::cli::launch_options::LaunchOptions::default(),
    )
    .await
    .expect("the launch runs");
    let seen = recorded(&job);
    assert_eq!(seen.verdict, VerdictWord::Restricted, "the node's read");
    assert!(
        seen.inputs.contains(&ward.display().to_string()),
        "{}",
        seen.inputs
    );
    assert!(
        seen.origins
            .iter()
            .any(|o| matches!(o, crate::custody::Origin::Node { .. })),
        "{:?}",
        seen.origins
    );
    assert!(
        !crate::paths::jobs_dir()
            .unwrap()
            .join(&job)
            .join(crate::jobs::LAUNCH_ARGS_FILE)
            .exists(),
        "no launch writes the legacy launch-args file"
    );
}

/// An `hpo` launch's custody judges its search space (a Choice naming the
/// clinical record, whichever value the one trial drew) in the shape a
/// trial that draws it runs with, records it with its launch provenance
/// (the folder relative paths name), and prints its verdict.
// The env lock must span the awaited launch: the launch reads these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn an_hpo_launch_records_the_custody_of_its_search_space() {
    let _lock = lock();
    let sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    let ward = clinical_path(&sandbox);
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
    crate::custody::gate::printed_verdicts();
    // The probe reports no metric, which may fail the search after its
    // trial ran; what its launch recorded is what is asked here.
    let ran = super::run_hpo(&registry(), cmd).await;
    let jobs = crate::jobs::list_jobs().unwrap();
    assert_eq!(jobs.len(), 1, "one search, one job: {ran:?}");
    let job = &jobs[0].id;
    let seen = recorded(job);
    assert_eq!(seen.verdict, VerdictWord::Restricted, "the search space");
    assert!(
        seen.origins.iter().any(|o| matches!(
            o,
            crate::custody::Origin::HpoChoice { dim, .. } if dim == "tag"
        )),
        "{:?}",
        seen.origins
    );
    assert!(
        seen.inputs.contains(&ward.display().to_string()),
        "{}",
        seen.inputs
    );
    let here = std::env::current_dir().unwrap();
    assert_eq!(
        seen.provenance["cwd"].as_str(),
        Some(here.to_str().unwrap()),
        "hpo records the folder its relative paths name"
    );
    let printed = crate::custody::gate::printed_verdicts();
    assert!(
        printed
            .iter()
            .any(|line| line.starts_with("custody: restricted (") && line.contains(job.as_str())),
        "{printed:?}"
    );
}

/// `--require-open` refuses a launch that is not Open before any job
/// exists, with its own exit code (77), and lets an Open one run.
// The env lock must span the awaited launch: the launch reads these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn require_open_refuses_before_minting() {
    let _lock = lock();
    let sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    let flags = crate::cli::launch_options::LaunchFlags {
        require_open: true,
        ..Default::default()
    };
    let required = || crate::cli::launch_options::LaunchOptions::from_flags(&flags).unwrap();
    let refused = launch_probe(&sandbox, &clinical_path(&sandbox), required())
        .await
        .expect_err("a Restricted launch is refused");
    assert_eq!(
        crate::cli::exit_code_of(&refused),
        crate::cli::exit::EXIT_NOT_OPEN
    );
    let text = format!("{refused:#}");
    assert!(text.contains("--require-open"), "{text}");
    assert!(text.contains("custody: restricted ("), "{text}");
    assert!(
        crate::jobs::list_jobs().unwrap().is_empty(),
        "no job directory is left"
    );
    assert!(!sandbox.marker().exists(), "nothing ran");
    let open = launch_probe(&sandbox, &sandbox.dir.path().join("open"), required())
        .await
        .expect("an Open launch runs");
    assert_eq!(recorded(&open).verdict, VerdictWord::Open);
    // The CLI flag reaches the launch.
    let argv = [
        "blut",
        "recipe",
        "run",
        "launcher_probe",
        "--args",
        "{}",
        "--require-open",
    ];
    assert!(
        format!("{:?}", Cli::try_parse_from(argv).expect("parse").command)
            .contains("require_open: true")
    );
}

/// G20: every launch prints its verdict line on stderr before it runs: an
/// Open one `custody: open`, a Restricted one its first reasons and where
/// to ask why.
// The env lock must span the awaited launch: the launch reads these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn every_launch_prints_its_verdict() {
    let _lock = lock();
    let sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    crate::custody::gate::printed_verdicts();
    let open = launch_probe(
        &sandbox,
        &sandbox.dir.path().join("open"),
        crate::cli::launch_options::LaunchOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        crate::custody::gate::printed_verdicts(),
        vec!["custody: open".to_string()]
    );
    let restricted = launch_probe(
        &sandbox,
        &clinical_path(&sandbox),
        crate::cli::launch_options::LaunchOptions::default(),
    )
    .await
    .unwrap();
    assert_ne!(open, restricted);
    let printed = crate::custody::gate::printed_verdicts();
    assert_eq!(printed.len(), 1, "{printed:?}");
    assert!(
        printed[0].starts_with("custody: restricted (restricted-record")
            && printed[0].ends_with(&format!("; blut export why {restricted})")),
        "{printed:?}"
    );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A misspelled or unowned artifact kind is found before a plan runs
//! (Quitetall/blut#175).
//!
//! The test cookbook `kt` owns `kt.window` and `kt.report`. Its stages
//! consume them as a plain input, as a list element, as a `list`, and in a
//! fan-in tuple; `typo` consumes the misspelled `kt.windw`, and `from_disk`
//! consumes `kt.upload`, which `kt` lists in `graph_inputs()`.

// One test at a time mutates the process environment (the `recipe run`
// test); it holds a std Mutex across the awaited CLI call.
#![allow(clippy::await_holding_lock)]

use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use blut::framework::Registry;
use blut::framework::artifact::{Artifact, ContentHash, ListOf};
use blut::framework::cookbook::{ArtifactDescriptor, Cookbook, KindFinding, RegistryError};
use blut::framework::error::{PlanError, StageError};
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::{PlanSpec, PlanSpecError, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext, StageDyn};
use blut::recipes::declarative::DeclarativeRecipe;
use blut::recipes::recipe::{RecipeCategory, RecipeDef};
use serde::{Deserialize, Serialize};

/// Declares an inline artifact type of kind `$kind`.
macro_rules! artifact {
    ($ty:ident, $kind:literal) => {
        #[derive(Clone, Debug, Serialize, Deserialize)]
        struct $ty(u32);
        impl Artifact for $ty {
            const KIND: &'static str = $kind;
            const SCHEMA: u32 = 1;
            const INLINE: bool = true;
            fn content_hash(&self) -> ContentHash {
                ContentHash::of_bytes(&self.0.to_le_bytes())
            }
            fn primary_path(&self) -> &Path {
                Path::new("")
            }
            fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
                Ok(self.content_hash())
            }
        }
    };
}

artifact!(Window, "kt.window");
artifact!(Report, "kt.report");
artifact!(Windw, "kt.windw");
artifact!(Upload, "kt.upload");

/// Declares a stage `$name` from `$in` to `$out` whose output is `$make`.
macro_rules! stage {
    ($ty:ident, $name:literal, $in:ty => $out:ty, $make:expr) => {
        struct $ty;
        #[async_trait]
        impl Stage for $ty {
            const NAME: &'static str = $name;
            const SCHEMA: u32 = 1;
            const RESOURCES: &'static [Resource] = &[Resource::Cpu];
            type Input = $in;
            type Output = $out;
            type Args = ();
            async fn run(
                &self,
                _ctx: &StageContext,
                _input: $in,
                _args: &(),
            ) -> Result<$out, StageError> {
                Ok($make)
            }
        }
    };
}

stage!(MakeWindow, "make_window", () => Window, Window(1));
stage!(MakeWindows, "make_windows", () => ListOf<Window>, ListOf(vec![Window(1)]));
stage!(PerWindow, "per_window", Window => Report, Report(2));
stage!(AllWindows, "all_windows", ListOf<Window> => Report, Report(3));
stage!(Merge, "merge", (Window, Report) => Report, Report(4));
stage!(FromDisk, "from_disk", Upload => Report, Report(5));
stage!(Typo, "typo", Windw => Report, Report(6));

/// The stages of `kt` without the misspelled one.
static CLEAN_STAGES: &[(&str, ErasedStageCtor)] = &[
    ("make_window", || Arc::new(MakeWindow)),
    ("make_windows", || Arc::new(MakeWindows)),
    ("per_window", || Arc::new(PerWindow)),
    ("all_windows", || Arc::new(AllWindows)),
    ("merge", || Arc::new(Merge)),
    ("from_disk", || Arc::new(FromDisk)),
];

/// [`CLEAN_STAGES`] and `typo`.
static TYPO_STAGES: &[(&str, ErasedStageCtor)] = &[
    ("make_window", || Arc::new(MakeWindow)),
    ("make_windows", || Arc::new(MakeWindows)),
    ("per_window", || Arc::new(PerWindow)),
    ("all_windows", || Arc::new(AllWindows)),
    ("merge", || Arc::new(Merge)),
    ("from_disk", || Arc::new(FromDisk)),
    ("typo", || Arc::new(Typo)),
];

static KT_KINDS: &[ArtifactDescriptor] = &[
    ArtifactDescriptor {
        kind: "kt.window",
        schema: 1,
    },
    ArtifactDescriptor {
        kind: "kt.report",
        schema: 1,
    },
];

fn schema() -> serde_json::Value {
    serde_json::json!({"type": "object", "properties": {}})
}

fn compile_make_window(
    _: serde_json::Value,
) -> Result<CompiledPlan, blut::framework::error::RecipeError> {
    let stage: Arc<dyn StageDyn> = Arc::new(MakeWindow);
    CompiledPlan::from_erased_chain(
        "kt_window",
        serde_json::json!({}),
        vec![(stage, serde_json::Value::Null)],
    )
    .map_err(|e| blut::framework::error::RecipeError::CompileFailed(e.to_string()))
}

static KT_RECIPE: RecipeDef = RecipeDef {
    name: "kt_window",
    description: "fixture",
    backend_id: "fixture",
    category: RecipeCategory::Eval,
    input_kinds: &[],
    output_kind: "kt.window",
    schedule: None,
    args_schema_fn: schema,
    compile_fn: compile_make_window,
};

/// A cookbook with a chosen name, stages, owned kinds and graph inputs.
struct Kt {
    name: &'static str,
    stages: &'static [(&'static str, ErasedStageCtor)],
    kinds: &'static [ArtifactDescriptor],
    inputs: &'static [&'static str],
}

impl Cookbook for Kt {
    fn name(&self) -> &'static str {
        self.name
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        if self.name == "kt" {
            static R: &[&RecipeDef] = &[&KT_RECIPE];
            R
        } else {
            &[]
        }
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        self.stages
    }
    fn artifacts(&self) -> &'static [ArtifactDescriptor] {
        self.kinds
    }
    fn graph_inputs(&self) -> &'static [&'static str] {
        self.inputs
    }
}

fn kt(stages: &'static [(&'static str, ErasedStageCtor)]) -> Kt {
    Kt {
        name: "kt",
        stages,
        kinds: KT_KINDS,
        inputs: &["kt.upload"],
    }
}

fn registry_of(cookbooks: Vec<Kt>) -> Registry {
    let mut reg = Registry::new();
    for c in cookbooks {
        reg.register(Box::new(c));
    }
    reg
}

fn errors(findings: &[KindFinding]) -> Vec<&KindFinding> {
    findings.iter().filter(|f| !f.is_note()).collect()
}

fn typo_finding() -> KindFinding {
    let reg = registry_of(vec![kt(TYPO_STAGES)]);
    let findings = reg.check_kinds();
    assert_eq!(errors(&findings).len(), 1, "{findings:?}");
    findings[0].clone()
}

#[test]
fn a_misspelled_kind_names_the_stage_the_kind_and_the_spelling() {
    let finding = typo_finding();
    let KindFinding::Unsourced {
        cookbook,
        stage,
        kind,
        suggestion,
    } = &finding
    else {
        panic!("expected Unsourced, got {finding:?}");
    };
    assert_eq!(
        (cookbook.as_str(), stage.as_str(), kind.as_str()),
        ("kt", "typo", "kt.windw")
    );
    assert_eq!(suggestion.as_deref(), Some("kt.window"));
    let message = finding.to_string();
    for part in ["'kt'", "'typo'", "'kt.windw'", "did you mean 'kt.window'?"] {
        assert!(message.contains(part), "{part} in {message}");
    }
}

#[test]
fn list_tuple_fan_in_and_graph_input_consumers_give_no_finding() {
    let reg = registry_of(vec![kt(CLEAN_STAGES)]);
    reg.validate().expect("valid");
    assert_eq!(reg.check_kinds(), Vec::new());
    // The rows do carry those consumers, so the check saw them.
    let table = reg.kind_table();
    let consumed: Vec<&str> = table
        .rows
        .iter()
        .flat_map(|r| r.consumes.iter().map(String::as_str))
        .collect();
    for kind in ["kt.window", "list", "tuple<2>", "kt.upload", "()"] {
        assert!(consumed.contains(&kind), "{kind} in {consumed:?}");
    }
    let lists = table
        .rows
        .iter()
        .find(|r| r.stage == "make_windows")
        .unwrap();
    assert_eq!(lists.produces, ["list", "kt.window"]);
}

#[test]
fn a_kind_in_graph_inputs_needs_no_producer_and_others_do() {
    // Without the graph input, `from_disk` has no source for `kt.upload`.
    let reg = registry_of(vec![Kt {
        inputs: &[],
        ..kt(CLEAN_STAGES)
    }]);
    let findings = reg.check_kinds();
    assert!(
        matches!(
            findings.as_slice(),
            [KindFinding::Unsourced { stage, kind, .. }] if stage == "from_disk" && kind == "kt.upload"
        ),
        "{findings:?}"
    );
    // Rows added by a caller (a manifest node) are checked by the same rule,
    // and a manifest input listed as a graph input is accepted.
    let mut table = registry_of(vec![kt(CLEAN_STAGES)]).kind_table();
    table.rows.push(blut::framework::cookbook::KindRow::new(
        "script",
        "node",
        vec!["script.csv".into(), "kt.reprot".into()],
        vec!["script.out".into()],
    ));
    table
        .graph_inputs
        .push(("script".into(), "script.csv".into()));
    let findings = table.check();
    assert!(
        matches!(
            findings.as_slice(),
            [KindFinding::Unsourced { cookbook, kind, suggestion: Some(s), .. }]
                if cookbook == "script" && kind == "kt.reprot" && s == "kt.report"
        ),
        "{findings:?}"
    );
}

#[test]
fn two_cookbooks_declaring_one_kind_are_refused_naming_both() {
    let reg = registry_of(vec![
        kt(CLEAN_STAGES),
        Kt {
            name: "dup",
            stages: &[],
            kinds: &[ArtifactDescriptor {
                kind: "kt.report",
                schema: 1,
            }],
            inputs: &[],
        },
    ]);
    let error = reg.validate().expect_err("two owners of kt.report");
    assert_eq!(
        error,
        RegistryError::DuplicateKind {
            kind: "kt.report".into(),
            first: "kt".into(),
            second: "dup".into(),
        }
    );
    let message = error.to_string();
    assert!(
        message.contains("'kt'") && message.contains("'dup'"),
        "{message}"
    );
}

#[test]
fn a_kind_prefixed_with_another_cookbooks_name_is_a_note() {
    let reg = registry_of(vec![
        kt(CLEAN_STAGES),
        Kt {
            name: "other",
            stages: &[],
            kinds: &[ArtifactDescriptor {
                kind: "kt.extra",
                schema: 1,
            }],
            inputs: &[],
        },
    ]);
    reg.validate().expect("valid");
    let findings = reg.check_kinds();
    assert_eq!(
        findings,
        [KindFinding::ForeignPrefix {
            cookbook: "other".into(),
            kind: "kt.extra".into(),
            prefix_cookbook: "kt".into(),
        }]
    );
    assert!(findings[0].is_note());
    let report = blut::cli::check_registry(&reg);
    assert!(!report.failed(), "a note does not fail the check");
}

#[test]
fn the_engine_cookbooks_have_zero_findings() {
    let mut reg = Registry::new();
    blut::checks::register(&mut reg);
    blut::connectors::register(&mut reg);
    blut::commands::register(&mut reg);
    #[cfg(feature = "p2p")]
    blut::p2p::smoke::register(&mut reg);
    reg.validate().expect("engine cookbooks are valid");
    assert!(!reg.kind_table().rows.is_empty());
    assert_eq!(reg.check_kinds(), Vec::new());
}

#[test]
fn the_compile_error_for_a_kind_break_names_the_likely_spelling() {
    let reg = registry_of(vec![kt(TYPO_STAGES)]);
    let spec = PlanSpec {
        name: "kt".into(),
        nodes: ["make_window", "typo"]
            .into_iter()
            .map(|stage| SpecNode {
                stage: stage.into(),
                args: serde_json::Value::Null,
                ..Default::default()
            })
            .collect(),
        edges: vec![(0, 1)],
        condition_gates: Vec::new(),
        expansions: Vec::new(),
        version: 1,
    };
    let error = match spec.compile(&reg) {
        Err(error) => error,
        Ok(_) => panic!("a kind break compiles"),
    };
    match &error {
        PlanSpecError::Plan {
            source:
                PlanError::KindBreakSuggestion {
                    kind_break,
                    suggestion,
                },
            ..
        } => {
            assert!(
                matches!(&**kind_break, PlanError::KindBreak { in_kind, .. } if in_kind == "kt.windw"),
                "{kind_break:?}"
            );
            assert_eq!(suggestion, "kt.window");
        }
        other => panic!("expected a kind break, got {other:?}"),
    }
    assert!(
        error.to_string().contains("did you mean 'kt.window'?"),
        "{error}"
    );

    let body = "name = \"kt\"\nbackend = \"local\"\n\n[[stages]]\nstage = \"make_window\"\n\n\
                [[stages]]\nstage = \"typo\"\n";
    let toml = DeclarativeRecipe::parse(body, "kt.toml").expect("parse");
    let error = match toml.compile(&reg) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("a kind break compiles"),
    };
    assert!(error.contains("did you mean 'kt.window'?"), "{error}");

    // A break between two kinds that both have a source gets no suggestion.
    let spec = PlanSpec {
        nodes: ["make_window", "from_disk"]
            .into_iter()
            .map(|stage| SpecNode {
                stage: stage.into(),
                args: serde_json::Value::Null,
                ..Default::default()
            })
            .collect(),
        ..spec
    };
    let error = match spec.compile(&reg) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("a kind break compiles"),
    };
    assert!(!error.contains("did you mean"), "{error}");
}

/// Run the CLI over `reg` with `args`.
fn cli(reg: Registry, args: &[&str]) -> anyhow::Result<()> {
    let argv: Vec<String> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(reg, argv))
}

#[test]
fn registry_check_exits_1_on_a_finding_and_0_without() {
    let _env = Sandbox::new();
    let error = cli(registry_of(vec![kt(TYPO_STAGES)]), &["registry", "check"])
        .expect_err("a finding fails the check");
    assert_eq!(blut::cli::exit_code_of(&error), 1, "{error}");
    let error = cli(
        registry_of(vec![kt(TYPO_STAGES)]),
        &["registry", "check", "--json"],
    )
    .expect_err("a finding fails the check");
    assert_eq!(blut::cli::exit_code_of(&error), 1, "{error}");
    cli(registry_of(vec![kt(CLEAN_STAGES)]), &["registry", "check"]).expect("no findings");

    let report = blut::cli::check_registry(&registry_of(vec![kt(TYPO_STAGES)]));
    assert!(report.failed());
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["findings"][0]["level"], "error");
    assert_eq!(json["findings"][0]["finding"], "unsourced");
    assert_eq!(json["findings"][0]["stage"], "typo");
    assert_eq!(json["findings"][0]["kind"], "kt.windw");
    assert_eq!(json["findings"][0]["suggestion"], "kt.window");
}

#[test]
fn a_normal_recipe_run_in_a_registry_with_findings_still_runs() {
    let sandbox = Sandbox::new();
    assert!(!registry_of(vec![kt(TYPO_STAGES)]).check_kinds().is_empty());
    cli(
        registry_of(vec![kt(TYPO_STAGES)]),
        &["recipe", "run", "kt_window"],
    )
    .expect("the run is not refused for a kind finding");
    let jobs = std::fs::read_dir(sandbox.dir.path().join("jobs"))
        .unwrap()
        .count();
    assert_eq!(jobs, 1, "one job ran");
}

/// One test at a time: the CLI tests point every BLUT state directory into a
/// temp dir through the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for its life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for name in blut::schedule::ENVIRONMENT_ALLOWLIST {
            sandbox.set(name, None);
        }
        let paths = [
            ("HOME", "home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
        ];
        for (name, rel) in paths {
            sandbox.set(name, Some(root.join(rel).into()));
        }
        for name in ["home", "jobs"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("BLUT_SYSTEMCTL", Some("no-systemctl".into()));
        sandbox.set("BLUT_BOOT_ID", Some("registry-kinds-boot".into()));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox.set("BLUT_KILL_ON_NAN", None);
        sandbox
    }

    fn set(&mut self, key: &str, value: Option<std::ffi::OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `recipe run --launcher k8s`: submit the recipe to a cluster as a
//! `BlutPlan`, follow it through `blut-operator`, and exit with its result.
//!
//! Mounted as a child of the `cli` module and glob-imported back.
//!
//! Nothing here executes a stage locally. The recipe is compiled here only to
//! refuse bad args before anything is submitted; the run itself is the
//! operator's pod executing `recipe run <name> --args <json>` with the same
//! cookbook. Ctrl-C, SIGTERM and `blut cancel <job>` delete the plan.

use super::*;

use crate::config::k8s_cluster::{
    ClusterSettings, ClusterSource, ClusterStatus, Kubectl, PlanMarker, check_inline_file,
    parse_status, plan_name, render_plan, write_marker,
};

/// Flags of `recipe run` that a cluster run cannot honour yet. Each one that
/// is set is refused rather than silently dropped.
pub(super) struct K8sUnsupported {
    pub config_mode: bool,
    pub shared_cache: bool,
    pub no_cache: bool,
    pub sync_io: bool,
    pub tenant_is_default: bool,
    pub experiment: bool,
}

impl K8sUnsupported {
    fn refuse(&self) -> Result<()> {
        let mut named = Vec::new();
        if self.config_mode {
            named.push("config mode (--config-dir/--config-name/--set/--sweep)");
        }
        if self.shared_cache {
            named.push("--shared-cache (give the plan a store: BLUT_K8S_STORE)");
        }
        if self.no_cache {
            named.push("--no-cache");
        }
        if self.sync_io {
            named.push("--sync-io");
        }
        if !self.tenant_is_default {
            named.push("--tenant other than `default`");
        }
        if self.experiment {
            named.push("--experiment");
        }
        if named.is_empty() {
            return Ok(());
        }
        Err(anyhow!(
            "--launcher k8s cannot carry {} to the cluster; drop them or run locally. \
             Nothing was submitted and nothing ran locally",
            named.join(", ")
        ))
    }
}

/// How often the plan's status is read.
const POLL: Duration = Duration::from_secs(2);
/// Consecutive failed status reads before the follower gives up (the plan
/// keeps running; the error says how to see or delete it).
const MAX_READ_FAILURES: u32 = 30;

/// `recipe run <name> --launcher k8s`: submit the named recipe with
/// `args_json` and follow it to a terminal phase. With `dry_run`, validate
/// and print the manifest without touching a cluster. `intent` is why the
/// run was launched, as the run ledger records it.
pub(super) async fn run_recipe_on_k8s(
    reg: &crate::framework::Catalog,
    name: &str,
    args_json: &str,
    dry_run: bool,
    unsupported: K8sUnsupported,
    intent: crate::run_ledger::Intent,
) -> Result<()> {
    unsupported.refuse()?;
    let settings = ClusterSettings::from_env().map_err(|e| anyhow!("{e}"))?;

    let raw: serde_json::Value = serde_json::from_str(args_json)
        .with_context(|| format!("parse --args as JSON: {args_json}"))?;
    if !raw.is_object() {
        return Err(anyhow!("--args must be a JSON object for --launcher k8s"));
    }
    refuse_registry_handles(&raw)?;
    let def = reg
        .find(name)
        .ok_or_else(|| anyhow!("recipe '{name}' not in catalog (see `blut recipe list`)"))?;
    validate_for_cluster(def, &raw)?;
    let source = ClusterSource::Recipe {
        name: name.to_string(),
        args: raw,
    };
    // Boxed: the follower's future holds it across every status read.
    let run_facts = Box::new(crate::run_record::surface_facts(reg, name, intent));
    // Its launch custody is judged over its arguments: the whole plan runs on
    // the cluster.
    submit_and_follow(
        settings,
        name,
        source,
        serde_json::Value::Null,
        dry_run,
        Some(run_facts),
    )
    .await
}

/// `recipe declare <file> --run --launcher k8s`: ship the recipe file inline
/// and follow the plan. The file is compiled here first, against this
/// binary's cookbooks, so a wrong stage name fails before submission.
pub(super) async fn run_file_on_k8s(
    reg: &crate::framework::Catalog,
    path: &std::path::Path,
    star_args: &str,
    unsupported: K8sUnsupported,
) -> Result<()> {
    unsupported.refuse()?;
    let settings = ClusterSettings::from_env().map_err(|e| anyhow!("{e}"))?;
    let shown = path.to_string_lossy();
    if crate::registry_db::parse_pointer_uri(&shown).is_some() {
        return Err(anyhow!(
            "--launcher k8s: {shown} resolves against this machine's deployment registry, \
             which the cluster cannot see; export the PlanSpec to a .json file and submit \
             that. Nothing was submitted"
        ));
    }
    let filename = path
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("read recipe file {}", path.display()))?;
    check_inline_file(&filename, &content).map_err(|e| anyhow!("{e}"))?;
    let is_star = filename.ends_with(".star");
    let parsed_args: serde_json::Value = serde_json::from_str(star_args)
        .with_context(|| format!("parse --args as JSON: {star_args}"))?;
    refuse_registry_handles(&parsed_args)?;
    if !is_star && star_args.trim() != "{}" {
        return Err(anyhow!(
            "--args is only for .star recipes; '{filename}' carries its own args"
        ));
    }
    let tenant = crate::tenant::Tenant::default();
    let (_, plan, _) = compile_declared_recipe(
        reg,
        path,
        star_args,
        &tenant,
        crate::config::launcher::LaunchTarget::Local,
    )
    .map_err(|e| anyhow!("{e:#}"))?;
    // The launch custody judges what it compiles to here beside the file:
    // every argument the plan gives a stage (each node's and map template's)
    // and those it was given. The whole plan runs on the cluster.
    let compiled = serde_json::json!([plan.launch_args(), parsed_args]);
    let source = ClusterSource::File {
        filename: filename.clone(),
        content,
        args: is_star.then(|| star_args.to_string()),
    };
    let label = filename
        .rsplit_once('.')
        .map(|(stem, _)| stem.to_string())
        .unwrap_or(filename);
    // `recipe declare --run` records no run (D10), here as on this machine.
    submit_and_follow(settings, &label, source, compiled, false, None).await
}

/// Check a named recipe's args here, before anything reaches the cluster:
/// a misspelled key or a wrong type fails now. The recipe is NOT compiled
/// here: compiling can check that paths in the args exist, and those are
/// paths inside the pod. The pod compiles it, and a failure there is the
/// plan's failure, reported by the follower.
fn validate_for_cluster(
    def: &crate::recipes::recipe::RecipeDef,
    raw: &serde_json::Value,
) -> Result<()> {
    crate::recipes::recipe::validate_args_against_schema(def.name, &(def.args_schema_fn)(), raw)
        .map_err(|e| anyhow!("recipe '{}': {e}", def.name))
}

fn refuse_registry_handles(args: &serde_json::Value) -> Result<()> {
    if crate::registry_args::names_registry_handles(args) {
        return Err(anyhow!(
            "--launcher k8s: the args name registry handles (dataset://, model or \
             experiment references), which resolve against this machine's registries; \
             the cluster pod cannot see them. Pass the resolved values instead. Nothing \
             was submitted"
        ));
    }
    Ok(())
}

/// Preflight the cluster, record a local job, create the plan, follow it.
/// The local job's run is recorded when `run_facts` says the launch is one.
/// The launch custody is judged over everything the launch gives the plan
/// ([`cluster_launch_args`]) and what the caller `compiled` from it here, and
/// a launch it keeps on this machine is refused first.
async fn submit_and_follow(
    settings: ClusterSettings,
    label: &str,
    source: ClusterSource,
    compiled: serde_json::Value,
    dry_run: bool,
    run_facts: Option<Box<crate::run_facts::RunFacts>>,
) -> Result<()> {
    let job_id = crate::jobs::new_job_id();
    let plan = plan_name(label, &job_id);

    if dry_run {
        let ns = settings
            .namespace
            .as_deref()
            .unwrap_or("<context namespace>");
        let manifest = render_plan(&settings, &plan, ns, &source, &job_id);
        println!(
            "{}",
            serde_json::to_string_pretty(&manifest).unwrap_or_default()
        );
        eprintln!("[dry-run] '{label}' compiles; the BlutPlan above was not submitted.");
        return Ok(());
    }

    let tenant = crate::tenant::Tenant::default();
    let custody = crate::export::LaunchCustody::judge(
        &tenant,
        serde_json::json!([cluster_launch_args(&source), compiled]),
        serde_json::json!({}),
    );
    cluster_custody(label, &tenant, custody.class())?;
    let kubectl = Kubectl::from_settings(&settings);
    {
        let k = kubectl.clone();
        tokio::task::spawn_blocking(move || k.preflight())
            .await
            .map_err(|e| anyhow!("{e}"))?
            .map_err(|e| anyhow!("{e}"))?;
    }
    let namespace = {
        let k = kubectl.clone();
        let configured = settings.namespace.clone();
        tokio::task::spawn_blocking(move || k.namespace(configured.as_deref()))
            .await
            .map_err(|e| anyhow!("{e}"))?
            .map_err(|e| anyhow!("{e}"))?
    };
    if settings.store_url.is_none() {
        eprintln!(
            "warning: BLUT_K8S_STORE is not set, so stage outputs stay in the plan's pod \
             and are gone when it is deleted"
        );
    }

    let manifest = render_plan(&settings, &plan, &namespace, &source, &job_id);
    let job_dir = crate::paths::job_dir(&job_id)?;
    // Every job directory carries its tenant and launch custody, with every
    // argument the custody judged: the export boundary withholds a job
    // minted without a tenant (D5) and judges it by those arguments, and the
    // sidecars keep one without either marker on the box
    // (docs/EXPORT_BOUNDARY.md).
    crate::jobs::write_launch_markers(&job_id, &tenant, &custody)
        .with_context(|| format!("write the tenant and custody of {job_id}"))?;
    crate::jobs::write_state(&job_id, JobState::Running)
        .with_context(|| format!("write Running state for {job_id}"))?;
    start_cluster_run(&job_id, label, &source, run_facts.as_deref())?;
    let _driver = crate::jobs::record_driver(&job_id);
    write_marker(
        &job_dir,
        &PlanMarker {
            namespace: namespace.clone(),
            name: plan.clone(),
            context: settings.context.clone(),
            kubectl: settings.kubectl.clone(),
        },
    )
    .map_err(|e| anyhow!("{e}"))?;

    let created = {
        let k = kubectl.clone();
        tokio::task::spawn_blocking(move || k.create(&manifest))
            .await
            .map_err(|e| anyhow!("{e}"))?
    };
    if let Err(e) = created {
        let _ = finish_cluster_run(&job_id, JobState::Failed);
        return Err(anyhow!("{e}"));
    }
    eprintln!("recipe {label}");
    eprintln!("job    {job_id}");
    eprintln!("plan   blutplan/{plan} in namespace {namespace} (blut-operator runs it)");
    eprintln!("       Ctrl-C or `blut cancel {job_id}` deletes it");

    let outcome = follow(&kubectl, &namespace, &plan, settings.pickup).await;
    match outcome {
        Followed::Finished(status) if status.phase.as_deref() == Some("Succeeded") => {
            finish_cluster_run(&job_id, JobState::Done)
                .with_context(|| format!("write Done state for {job_id}"))?;
            print_stages(&status);
            eprintln!(
                "done — {} (BlutPlan {namespace}/{plan})",
                status.message.as_deref().unwrap_or("succeeded")
            );
            Ok(())
        }
        Followed::Finished(status) => {
            let _ = finish_cluster_run(&job_id, JobState::Failed);
            print_stages(&status);
            Err(anyhow!(
                "BlutPlan {namespace}/{plan} failed: {}",
                status.message.as_deref().unwrap_or("no message")
            ))
        }
        Followed::Interrupted => {
            let deleted = {
                let k = kubectl.clone();
                let (ns, p) = (namespace.clone(), plan.clone());
                tokio::task::spawn_blocking(move || k.delete(&ns, &p)).await
            };
            let _ = finish_cluster_run(&job_id, JobState::Cancelled);
            match deleted {
                Ok(Ok(())) => Err(anyhow!(
                    "cancelled: BlutPlan {namespace}/{plan} deleted (its Job and pods go with it)"
                )),
                Ok(Err(e)) => Err(anyhow!(
                    "cancelled, but deleting BlutPlan {namespace}/{plan} failed: {e}; delete \
                     it with `kubectl delete blutplan {plan} -n {namespace}`"
                )),
                Err(e) => Err(anyhow!("cancelled; delete task failed: {e}")),
            }
        }
        Followed::NotPickedUp(waited) => {
            let k = kubectl.clone();
            let (ns, p) = (namespace.clone(), plan.clone());
            let _ = tokio::task::spawn_blocking(move || k.delete(&ns, &p)).await;
            let _ = finish_cluster_run(&job_id, JobState::Failed);
            Err(anyhow!(
                "no blut-operator reported on BlutPlan {namespace}/{plan} within {}s, so it \
                 was deleted. The CRD is installed but the operator is not running or \
                 cannot see namespace {namespace} (kubectl -n blut-system get pods); \
                 BLUT_K8S_PICKUP_SECS sets the wait",
                waited.as_secs()
            ))
        }
        Followed::Vanished => {
            let _ = finish_cluster_run(&job_id, JobState::Cancelled);
            Err(anyhow!(
                "BlutPlan {namespace}/{plan} was deleted before it finished"
            ))
        }
        Followed::LostContact(e) => {
            let _ = finish_cluster_run(&job_id, JobState::Failed);
            Err(anyhow!(
                "lost contact with the cluster ({e}); BlutPlan {namespace}/{plan} may still \
                 be running: `kubectl get blutplan {plan} -n {namespace}`; delete it with \
                 `blut cancel {job_id}`"
            ))
        }
    }
}

/// Every argument a cluster launch of `source` gives the plan: a recipe's
/// args, or an inline file's text (and its parsed JSON, when it is JSON) and
/// its `--args`. What its launch custody judges.
fn cluster_launch_args(source: &ClusterSource) -> serde_json::Value {
    let parsed = |text: &str| {
        let mut forms = vec![serde_json::Value::String(text.to_string())];
        forms.extend(serde_json::from_str::<serde_json::Value>(text).ok());
        forms
    };
    match source {
        ClusterSource::Recipe { args, .. } => args.clone(),
        ClusterSource::File { content, args, .. } => {
            let mut all = parsed(content);
            all.extend(args.as_deref().into_iter().flat_map(parsed));
            serde_json::Value::Array(all)
        }
    }
}

/// Record the start of cluster job `job_id`'s run in the run ledger, when
/// `run_facts` says the launch is one. The config fingerprint is taken over a
/// recipe's args; a recipe file's are its content and `--args`.
fn start_cluster_run(
    job_id: &str,
    label: &str,
    source: &ClusterSource,
    run_facts: Option<&crate::run_facts::RunFacts>,
) -> Result<()> {
    let args = cluster_args(source);
    let facts = crate::run_record::LaunchFacts {
        recipe: label,
        args: &args,
        experiment: None,
        run_facts,
        handles: None,
    };
    crate::run_record::start_run(job_id, &crate::tenant::Tenant::default(), &facts)
        .with_context(|| format!("record the start of {job_id} in the run ledger"))?;
    Ok(())
}

/// The launch `custody` of a cluster launch in `tenant`, when it may leave
/// this machine. The whole plan runs on the cluster, so a launch whose
/// tenant or custody is restricted is refused before anything ran.
fn cluster_custody(
    label: &str,
    tenant: &crate::tenant::Tenant,
    custody: blut_types::trust::DataClass,
) -> Result<blut_types::trust::DataClass> {
    crate::export::require_placeable(
        tenant,
        custody,
        crate::config::launcher::LaunchTarget::K8s,
        &format!("'{label}'"),
    )
    .map_err(|e| anyhow!("{e}"))?;
    Ok(custody)
}

/// The arguments a cluster launch of `source` is given: a recipe's args; a
/// recipe file's content and `--args`.
fn cluster_args(source: &ClusterSource) -> serde_json::Value {
    match source {
        ClusterSource::Recipe { args, .. } => args.clone(),
        ClusterSource::File { content, args, .. } => {
            serde_json::json!({ "content": content, "args": args })
        }
    }
}

/// End cluster job `job_id` in `state`, and its run with it. The follower
/// sees only the plan's phase, so the outcome is the state's.
fn finish_cluster_run(job_id: &str, state: JobState) -> Result<()> {
    crate::run_record::finish_run(job_id, state, &crate::run_record::OutcomeSrc::State)
        .map_err(|e| anyhow!("{e}"))
}

enum Followed {
    Finished(ClusterStatus),
    Interrupted,
    NotPickedUp(Duration),
    Vanished,
    LostContact(String),
}

/// Resolves on the first SIGTERM or Ctrl-C.
async fn interrupted() {
    let term = async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            if let Ok(mut s) = signal(SignalKind::terminate()) {
                s.recv().await;
            }
        }
        #[cfg(not(unix))]
        {
            std::future::pending::<()>().await;
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term => {}
    }
}

async fn follow(kubectl: &Kubectl, namespace: &str, plan: &str, pickup: Duration) -> Followed {
    let started = std::time::Instant::now();
    let stop = interrupted();
    tokio::pin!(stop);
    let mut last_line = String::new();
    let mut failures = 0u32;
    loop {
        let read = {
            let k = kubectl.clone();
            let (ns, p) = (namespace.to_string(), plan.to_string());
            tokio::task::spawn_blocking(move || k.get(&ns, &p))
        };
        let doc = tokio::select! {
            _ = &mut stop => return Followed::Interrupted,
            r = read => r,
        };
        match doc {
            Ok(Ok(Some(doc))) => {
                failures = 0;
                let status = parse_status(&doc);
                let line = format!(
                    "{} {}",
                    status.phase.as_deref().unwrap_or("Submitted"),
                    status.message.as_deref().unwrap_or("")
                );
                if line != last_line {
                    eprintln!("[k8s] {}", line.trim_end());
                    last_line = line;
                }
                if status.is_terminal() {
                    return Followed::Finished(status);
                }
                if status.phase.is_none() && started.elapsed() > pickup {
                    return Followed::NotPickedUp(pickup);
                }
            }
            Ok(Ok(None)) => return Followed::Vanished,
            Ok(Err(e)) => {
                failures += 1;
                if failures >= MAX_READ_FAILURES {
                    return Followed::LostContact(e.to_string());
                }
            }
            Err(e) => return Followed::LostContact(e.to_string()),
        }
        tokio::select! {
            _ = &mut stop => return Followed::Interrupted,
            _ = tokio::time::sleep(POLL) => {}
        }
    }
}

fn print_stages(status: &ClusterStatus) {
    for (stage, state) in &status.stages {
        eprintln!("  {stage:<32} {state}");
    }
}

#[cfg(test)]
mod tests {
    use super::{K8sUnsupported, cluster_custody, validate_for_cluster};
    use crate::recipes::recipe::{RecipeCategory, RecipeDef};

    /// The whole plan runs on the cluster, and a k8s launch was gated by
    /// nothing but its (always default) tenant: one whose arguments carry a
    /// restriction marker was submitted.
    #[test]
    fn a_cluster_launch_whose_custody_is_restricted_is_refused() {
        use blut_types::trust::DataClass;
        let tenant = crate::tenant::Tenant::default();
        let marked = serde_json::json!({"data": {"data_class": "clinical"}});
        let custody = crate::export::launch_custody(&tenant, &marked, None);
        assert_eq!(custody, DataClass::Restricted);
        let err = cluster_custody("toy", &tenant, custody)
            .unwrap_err()
            .to_string();
        assert!(err.contains("launch custody is restricted"), "{err}");
        assert!(err.contains("Nothing ran"), "{err}");
        let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
        assert!(cluster_custody("toy", &clinical, DataClass::Internal).is_err());
        assert_eq!(
            cluster_custody("toy", &tenant, DataClass::Internal).unwrap(),
            DataClass::Internal
        );
    }

    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct PathArgs {
        checkpoint_path: std::path::PathBuf,
    }

    /// A recipe whose compile checks a path, as cookbook recipes do.
    static CHECKS_PATHS: RecipeDef = RecipeDef {
        name: "checks_paths",
        description: "d",
        backend_id: "b",
        category: RecipeCategory::User,
        input_kinds: &[],
        output_kind: "k",
        schedule: None,
        args_schema_fn: crate::recipes::recipe::schema_of::<PathArgs>,
        compile_fn: |_| {
            Err(crate::framework::RecipeError::CompileFailed(
                "checkpoint_path not found on this machine".into(),
            ))
        },
    };

    #[test]
    fn args_are_checked_against_the_schema_not_by_compiling_here() {
        // A path that exists only in the pod must not be refused here.
        validate_for_cluster(
            &CHECKS_PATHS,
            &serde_json::json!({"checkpoint_path": "/only/in/the/pod"}),
        )
        .unwrap();
        // A misspelled or missing key still fails before submission.
        for (args, needle) in [
            (
                serde_json::json!({"checkpoint_pth": "/x"}),
                "checkpoint_path",
            ),
            (
                serde_json::json!({"checkpoint_path": "/x", "epochz": 2}),
                "epochz",
            ),
        ] {
            let err = validate_for_cluster(&CHECKS_PATHS, &args)
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{err}");
        }
    }

    fn none() -> K8sUnsupported {
        K8sUnsupported {
            config_mode: false,
            shared_cache: false,
            no_cache: false,
            sync_io: false,
            tenant_is_default: true,
            experiment: false,
        }
    }

    #[test]
    fn plain_flags_pass_and_each_unsupported_one_is_named() {
        none().refuse().unwrap();
        let err = K8sUnsupported {
            config_mode: true,
            no_cache: true,
            tenant_is_default: false,
            ..none()
        }
        .refuse()
        .unwrap_err()
        .to_string();
        for needle in [
            "config mode",
            "--no-cache",
            "--tenant",
            "nothing ran locally",
        ] {
            assert!(err.contains(needle), "{err:?} should name {needle:?}");
        }
    }
}

/// The run record of a cluster launch, through the helpers its follower calls
/// (EX-runrec). No cluster is needed: the follower only maps what it saw to a
/// job state.
#[cfg(test)]
mod run_record_tests {
    use super::{ClusterSource, JobState, finish_cluster_run, start_cluster_run};
    use crate::run_record::test_support::Sandbox;

    #[tokio::test]
    async fn a_cluster_recipe_run_records_one_start_and_one_end() {
        let sandbox = Sandbox::new();
        let source = ClusterSource::Recipe {
            name: "toy".into(),
            args: serde_json::json!({"seed": 1, "lr": 0.1}),
        };
        let facts = crate::run_record::surface_facts(
            &crate::framework::Catalog::new(),
            "toy",
            crate::run_ledger::Intent::Probe,
        );
        for (job, state, outcome) in [
            ("k-done", JobState::Done, "completed"),
            ("k-failed", JobState::Failed, "failed"),
            ("k-cancelled", JobState::Cancelled, "killed"),
        ] {
            crate::paths::job_dir(job).unwrap();
            start_cluster_run(job, "toy", &source, Some(&facts)).unwrap();
            finish_cluster_run(job, state).unwrap();
            let started = sandbox.records("run_started", job);
            let ended = sandbox.records("run_ended", job);
            assert_eq!((started.len(), ended.len()), (1, 1), "{job}");
            assert_eq!(started[0]["recipe"], "toy");
            assert_eq!(started[0]["seed"], 1);
            assert_eq!(ended[0]["outcome"], outcome);
            assert_eq!(crate::jobs::read_state(job).unwrap(), state);
        }

        // `recipe declare --run --launcher k8s` records no run.
        crate::paths::job_dir("k-file").unwrap();
        let file = ClusterSource::File {
            filename: "p.json".into(),
            content: "{}".into(),
            args: None,
        };
        start_cluster_run("k-file", "p", &file, None).unwrap();
        finish_cluster_run("k-file", JobState::Done).unwrap();
        assert!(sandbox.records("run_started", "k-file").is_empty());
        assert_eq!(crate::jobs::read_state("k-file").unwrap(), JobState::Done);
        sandbox.verify().await;
    }
}

#[cfg(test)]
mod custody_tests {
    use super::{ClusterSettings, ClusterSource, submit_and_follow};
    use crate::run_record::test_support::Sandbox;

    /// A kubectl that answers the preflight, creates the plan and reports it
    /// done: no cluster is reached. A probe run exits at once (see below).
    const FAKE_KUBECTL: &str = r#"#!/bin/sh
[ -n "$FAKE_KUBECTL_PROBE" ] && exit 0
case "$*" in
  *current-context*) echo test ;;
  *api-resources*) echo blutplans.blut.lamquant.dev ;;
  *"config view"*) echo blut ;;
  *create*) cat > /dev/null; echo blutplan/p ;;
  *"get blutplan"*) echo '{"status":{"phase":"Succeeded"}}' ;;
esac
exit 0
"#;

    /// A cluster launch judges its custody over everything it gives the plan
    /// (an inline file's text and its `--args`): a file whose only clinical
    /// read is a node's path is Restricted, and refused, since the whole plan
    /// runs on the cluster. An open one records its custody with the
    /// arguments it judged, and an export judges the job by them: once the
    /// path its node names is recorded clinical, the job is withheld though
    /// its marker records it open.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_cluster_launch_records_the_custody_of_its_file() {
        use std::os::unix::fs::PermissionsExt;
        let sandbox = Sandbox::new();
        let kubectl = sandbox.root().join("kubectl");
        std::fs::write(&kubectl, FAKE_KUBECTL).unwrap();
        std::fs::set_permissions(&kubectl, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Another test thread that forked while the script was open for
        // writing holds that descriptor until its child execs, and running
        // the script meanwhile fails with ETXTBSY: one probe run that
        // succeeds proves no such copy is left.
        for attempt in 0.. {
            match std::process::Command::new(&kubectl)
                .env("FAKE_KUBECTL_PROBE", "1")
                .status()
            {
                Ok(_) => break,
                Err(e) if e.raw_os_error() == Some(26) && attempt < 100 => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("fake kubectl probe: {e}"),
            }
        }
        let stores = crate::export::Stores::from_env().unwrap();
        std::fs::create_dir_all(stores.datasets.parent().unwrap()).unwrap();
        let record = |id: &str, path: &std::path::Path, digit: &str| {
            crate::datasets_db::add(
                &crate::datasets_db::open_at(&stores.datasets).unwrap(),
                &crate::datasets_db::DatasetRecord {
                    id: id.into(),
                    name: id.into(),
                    kind: "edf".into(),
                    source_path: path.to_path_buf(),
                    sha256: digit.repeat(64),
                    n_examples: 1,
                    n_tokens: None,
                    created_at: 1,
                    metadata: Some(r#"{"clinical":true}"#.into()),
                },
            )
            .unwrap();
        };
        let settings = || {
            ClusterSettings::from_lookup(|key| match key {
                "BLUT_K8S_IMAGE" => Some("cookbook:1".into()),
                "BLUT_K8S_NAMESPACE" => Some("blut".into()),
                "BLUT_KUBECTL" => Some(kubectl.display().to_string()),
                _ => None,
            })
            .unwrap()
        };
        let naming = |path: &std::path::Path| ClusterSource::File {
            filename: "p.json".into(),
            content: serde_json::json!({
                "name": "p",
                "nodes": [{ "id": "a", "stage": "s", "args": { "data": path } }],
            })
            .to_string(),
            args: None,
        };
        let ward = sandbox.root().join("ward").join("rec.edf");
        record("id-ward", &ward, "5");
        let refused = submit_and_follow(
            settings(),
            "p",
            naming(&ward),
            serde_json::Value::Null,
            false,
            None,
        )
        .await
        .expect_err("a restricted cluster launch is refused")
        .to_string();
        assert!(
            refused.contains("launch custody is restricted"),
            "{refused}"
        );
        assert!(
            crate::jobs::list_jobs().unwrap().is_empty(),
            "no job minted"
        );

        // Another base name: the restricted record's (`rec.edf`) names it
        // wherever it appears (docs/EXPORT_BOUNDARY.md §3.3 item 5).
        let later = sandbox.root().join("later").join("run.edf");
        submit_and_follow(
            settings(),
            "p",
            naming(&later),
            serde_json::Value::Null,
            false,
            None,
        )
        .await
        .expect("the fake cluster runs the plan");
        let jobs = crate::jobs::list_jobs().unwrap();
        assert_eq!(jobs.len(), 1);
        let job = jobs[0].id.clone();
        let dir = stores.jobs.join(&job);
        let custody = std::fs::read_to_string(dir.join(blut_types::trust::CUSTODY_MARKER)).unwrap();
        assert_eq!(custody.trim(), "internal");
        let judged = std::fs::read_to_string(dir.join(crate::jobs::LAUNCH_ARGS_FILE)).unwrap();
        assert!(judged.contains(&later.display().to_string()), "{judged}");
        // The launch wrote its markers and no v2 custody record, so the
        // allowlist withholds the job (docs/EXPORT_BOUNDARY.md §12).
        let db = crate::lineage_db::LineageDb::empty().unwrap();
        let allowed = crate::export::ExportBoundary::open(&db, &stores)
            .unwrap()
            .allows(crate::export::Subject::Job(&job))
            .unwrap();
        assert!(!allowed, "a job without a v2 custody record is withheld");
    }
}

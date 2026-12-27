// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `recipe run --launcher k8s`: submit the recipe to a cluster as a
//! `BlutPlan`, follow it through `blut-operator`, and exit with its result.
//!
//! Mounted as a child of the `cli` module and glob-imported back.
//!
//! Nothing here executes a stage locally. The recipe is compiled here only to
//! refuse bad args and to judge its custody before anything is submitted
//! (docs/EXPORT_BOUNDARY.md §4.1); the run itself is the
//! operator's pod executing `recipe run <name> --args <json>` with the same
//! cookbook. Ctrl-C, SIGTERM and `blut cancel <job>` delete the plan.

use super::*;

use crate::config::k8s_cluster::{
    ClusterSettings, ClusterSource, ClusterStatus, Kubectl, PlanMarker, check_inline_file,
    inline_file_name, parse_status, plan_name, render_plan, write_marker,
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
    // The whole plan runs on the cluster, so its custody is judged over what
    // the recipe compiles to here, in judge mode (O7): a compile here that
    // fails (a path that exists only in the pod) leaves it unjudgeable, and
    // a k8s launch that is not Open is refused.
    let compiled = (!dry_run).then(|| (def.compile_fn)(source_args(&source).clone()));
    submit_and_follow(settings, name, source, compiled, dry_run, Some(run_facts)).await
}

/// The args a named recipe launch gives the cluster.
fn source_args(source: &ClusterSource) -> &serde_json::Value {
    match source {
        ClusterSource::Recipe { args, .. } => args,
        ClusterSource::File { .. } => &serde_json::Value::Null,
    }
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
    // The launch's custody is judged over what it compiles to here beside
    // the file: every argument the plan gives a stage (each node's and map
    // template's) and those it was given. The whole plan runs on the
    // cluster. The file's own name is not judged, so the cluster gets
    // `plan.<ext>` and a plan named `plan-<job>` (K8S-1); it is shown here
    // only.
    let source = file_source(&filename, content, is_star.then(|| star_args.to_string()));
    let label = filename
        .rsplit_once('.')
        .map(|(stem, _)| stem.to_string())
        .unwrap_or(filename);
    // `recipe declare --run` records no run (D10), here as on this machine.
    submit_and_follow(settings, &label, source, Some(Ok(plan)), false, None).await
}

/// What a recipe file named `filename` (checked by `check_inline_file`)
/// with `content` and a `.star` file's `args` gives the cluster: its
/// content and args under [`inline_file_name`], never its own name, which
/// nothing judged (K8S-1).
fn file_source(filename: &str, content: String, args: Option<String>) -> ClusterSource {
    ClusterSource::File {
        filename: inline_file_name(filename),
        content,
        args,
    }
}

/// Check a named recipe's args here, before anything reaches the cluster:
/// a misspelled key or a wrong type fails now. The recipe is compiled here
/// only to judge its custody (a compile that fails here, say on a path
/// that exists only in the pod, leaves the launch unjudgeable, so refused);
/// the pod compiles it again, and a failure there is the plan's failure,
/// reported by the follower.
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
/// The launch is judged (docs/EXPORT_BOUNDARY.md §4.1) over everything it
/// gives the plan ([`cluster_launch_args`], the settings' text) and the plan
/// it `compiled` to here, and refused before anything is written unless it
/// is Open: a compile here that failed leaves it unjudgeable. The job
/// directory records what was judged (`custody-inputs.json`) first. `label`
/// names the launch here; the cluster gets
/// [`ClusterSource::plan_label`].
///
/// The plan is created only while the job is Open, and the follower deletes
/// it as soon as the job is not (tightened, revoked by a sweep): the
/// cluster run stops, and nothing more of it leaves (§4.4, K8S-2).
async fn submit_and_follow(
    settings: ClusterSettings,
    label: &str,
    source: ClusterSource,
    compiled: Option<
        std::result::Result<crate::framework::plan::CompiledPlan, crate::framework::RecipeError>,
    >,
    dry_run: bool,
    run_facts: Option<Box<crate::run_facts::RunFacts>>,
) -> Result<()> {
    let job_id = crate::jobs::new_job_id();
    let plan = plan_name(source.plan_label(), &job_id);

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
    let custody = judge_cluster_launch(&job_id, &tenant, label, &source, &settings, compiled)?;
    let run = custody.run_custody();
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
    // The job directory records the launch's custody before anything else
    // (custody.json, what it judged, the tenant marker: X17), then its
    // provenance (the folder its relative paths name) and state.
    let receipt = super::recipe::record_custody(&custody, &job_id)?;
    crate::jobs::write_provenance(&job_id, crate::lineage_db::git_head_sha())
        .with_context(|| format!("persist provenance for {job_id}"))?;
    crate::jobs::write_state(&job_id, JobState::Running)
        .with_context(|| format!("write Running state for {job_id}"))?;
    start_cluster_run(&receipt, label, &source, run_facts.as_deref())?;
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

    // A sweep may have revoked the job since its record was written, or a
    // registry change no sweep has reached yet restricted it: what is no
    // longer Open is not sent. Asked as every point off the box asks it,
    // with the restriction epoch settled (§4.2), not from the log alone.
    if !crate::custody::gate::may_leave_off_thread(run.clone()).await {
        let _ = finish_cluster_run(&job_id, JobState::Cancelled);
        return Err(anyhow!(
            "job {job_id} is no longer Open (blut export why {job_id}), so BlutPlan \
             {namespace}/{plan} was not created. Nothing was submitted"
        ));
    }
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

    let outcome = follow(&kubectl, &namespace, &plan, settings.pickup, run.clone()).await;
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
        Followed::Withdrawn => {
            let deleted = {
                let k = kubectl.clone();
                let (ns, p) = (namespace.clone(), plan.clone());
                tokio::task::spawn_blocking(move || k.delete(&ns, &p)).await
            };
            let _ = finish_cluster_run(&job_id, JobState::Cancelled);
            let why = format!(
                "job {job_id} is no longer Open (tightened or revoked: blut export why \
                 {job_id}), and restricted work does not run off this machine"
            );
            match deleted {
                Ok(Ok(())) => Err(anyhow!(
                    "{why}: BlutPlan {namespace}/{plan} deleted (its Job and pods go with it)"
                )),
                Ok(Err(e)) => Err(anyhow!(
                    "{why}, but deleting BlutPlan {namespace}/{plan} failed: {e}; delete it \
                     with `kubectl delete blutplan {plan} -n {namespace}`"
                )),
                Err(e) => Err(anyhow!("{why}; the delete task failed: {e}")),
            }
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
/// its `--args` (`Cluster`).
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

/// Judge the cluster launch `label` of job `job_id` in `tenant`
/// (docs/EXPORT_BOUNDARY.md §4.1): over what `source` gives the cluster
/// ([`cluster_launch_args`]), the text of `settings` the manifest carries
/// ([`ClusterSettings::manifest_words`], §4.4) and the plan it `compiled`
/// to here. The whole plan runs on the cluster, so one that is not Open is
/// refused, and one whose compile here failed (or was not tried) is
/// unjudgeable, so refused too (O7). Prints the verdict line either way.
fn judge_cluster_launch(
    job_id: &str,
    tenant: &crate::tenant::Tenant,
    label: &str,
    source: &ClusterSource,
    settings: &ClusterSettings,
    compiled: Option<
        std::result::Result<crate::framework::plan::CompiledPlan, crate::framework::RecipeError>,
    >,
) -> Result<crate::custody::gate::JudgedLaunch> {
    let plan = match compiled {
        Some(Ok(plan)) => plan,
        failed => {
            let unjudgeable = crate::custody::Verdict::Restricted(vec![crate::custody::Reason {
                code: crate::custody::ReasonCode::Unjudgeable,
                origin: Some(crate::custody::Origin::Cluster),
                pointer: String::new(),
            }]);
            crate::custody::gate::print_verdict(job_id, &unjudgeable);
            let why = match failed {
                Some(Err(error)) => error.to_string(),
                _ => "it was not compiled".to_string(),
            };
            return Err(anyhow!(
                "--launcher k8s cannot place '{label}': it does not compile on this machine \
                 ({why}), so its custody cannot be judged, and only an Open launch leaves \
                 this machine. Nothing was submitted"
            ));
        }
    };
    let mut inputs = crate::custody::LaunchInputs::default();
    inputs.add_cluster(cluster_launch_args(source));
    let settings = settings.manifest_words();
    if !settings.is_empty() {
        inputs.add_cluster(serde_json::Value::Array(settings));
    }
    inputs.add_plan(&plan);
    // The stages run in the cluster, whose processes this host does not
    // start: `$NAME` expands from this process's environment alone.
    super::recipe::judge_launch(
        job_id,
        tenant,
        inputs,
        Some(&plan),
        &[],
        false,
        crate::config::launcher::LaunchTarget::K8s,
        &format!("'{label}'"),
    )
}

/// Record the start of cluster job `job_id`'s run in the run ledger, when
/// `run_facts` says the launch is one. The config fingerprint is taken over a
/// recipe's args; a recipe file's are its content and `--args`.
fn start_cluster_run(
    receipt: &crate::custody::CustodyReceipt,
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
    crate::run_record::start_run(receipt, &crate::tenant::Tenant::default(), &facts)
        .with_context(|| format!("record the start of {} in the run ledger", receipt.job_id()))?;
    Ok(())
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
    /// The job stopped being Open while its plan ran.
    Withdrawn,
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

/// Follow plan `plan` to a terminal phase, reading its status every
/// [`POLL`]. Before each read it asks `still_open` whether the job's bytes
/// may still leave (its custody with the restriction epoch settled, §4.2):
/// a job tightened, revoked or restricted in the registry meanwhile is
/// [`Followed::Withdrawn`], for the caller to delete the plan.
async fn follow(
    kubectl: &Kubectl,
    namespace: &str,
    plan: &str,
    pickup: Duration,
    still_open: std::sync::Arc<dyn crate::custody::gate::LeaveCheck>,
) -> Followed {
    let started = std::time::Instant::now();
    let stop = interrupted();
    tokio::pin!(stop);
    let mut last_line = String::new();
    let mut failures = 0u32;
    loop {
        if !crate::custody::gate::may_leave_off_thread(still_open.clone()).await {
            return Followed::Withdrawn;
        }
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
    use super::{
        ClusterSettings, ClusterSource, K8sUnsupported, judge_cluster_launch, validate_for_cluster,
    };
    use crate::recipes::recipe::{RecipeCategory, RecipeDef};

    /// The least a cluster launch is configured with: its image.
    fn settings() -> ClusterSettings {
        ClusterSettings::from_lookup(|key| (key == "BLUT_K8S_IMAGE").then(|| "cookbook:1".into()))
            .unwrap()
    }

    /// A named k8s recipe was judged by its arguments alone, and never
    /// compiled here: what its compiled nodes read was not judged at all
    /// (X22). It is judged on its compile here, in judge mode: a compile
    /// that fails here (a path that exists only in the pod) or none at all
    /// leaves it unjudgeable, a node that reads a restricted record leaves
    /// it Restricted, and either is refused before any job exists, since
    /// the whole plan runs on the cluster. An Open one is judged over the
    /// cluster source and every compiled node.
    #[test]
    fn k8s_named_recipe_is_judged_on_its_local_compile_and_refused_when_not_open() {
        let sandbox = crate::run_record::test_support::Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
        let ward = sandbox.root().join("ward");
        judge.restrict(ward.display().to_string());
        let tenant = crate::tenant::Tenant::default();
        let source = ClusterSource::Recipe {
            name: "toy".into(),
            args: serde_json::json!({"epochs": 2}),
        };
        let plan = |data: &std::path::Path| {
            crate::framework::plan::CompiledPlan::args_only_for_test(
                serde_json::json!({"epochs": 2}),
                vec![serde_json::json!({"data": data})],
                Vec::new(),
            )
        };
        let failed = Some(Err(crate::framework::RecipeError::CompileFailed(
            "checkpoint_path not found on this machine".into(),
        )));
        for (job, compiled, needle) in [
            ("k-uncompiled", failed, "does not compile on this machine"),
            ("k-none", None, "does not compile on this machine"),
            (
                "k-ward",
                Some(Ok(plan(&ward.join("rec.edf")))),
                "cannot place 'toy'",
            ),
        ] {
            let refused = judge_cluster_launch(job, &tenant, "toy", &source, &settings(), compiled)
                .expect_err("a k8s launch that is not Open is refused")
                .to_string();
            assert!(refused.contains(needle), "{job}: {refused}");
            assert!(refused.contains("Nothing"), "{job}: {refused}");
            assert!(
                !crate::paths::jobs_dir().unwrap().join(job).exists(),
                "{job}: refused before any job exists"
            );
        }
        let open = judge_cluster_launch(
            "k-open",
            &tenant,
            "toy",
            &source,
            &settings(),
            Some(Ok(plan(&sandbox.root().join("open").join("rec.edf")))),
        )
        .expect("an Open k8s launch is placed");
        assert_eq!(open.verdict(), &crate::custody::Verdict::Open);
        let origins: Vec<_> = open
            .inputs()
            .values
            .iter()
            .map(|(o, _)| o.clone())
            .collect();
        assert!(
            origins.contains(&crate::custody::Origin::Cluster),
            "{origins:?}"
        );
        assert!(
            origins.contains(&crate::custody::Origin::Node { id: "0".into() }),
            "{origins:?}"
        );
        // A restricted tenant never leaves the box, Open or not.
        let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
        assert!(
            judge_cluster_launch(
                "k-clinical",
                &clinical,
                "toy",
                &source,
                &settings(),
                Some(Ok(plan(&sandbox.root().join("open").join("rec.edf")))),
            )
            .is_err()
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
            start_cluster_run(&sandbox.custody(job), "toy", &source, Some(&facts)).unwrap();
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
        start_cluster_run(&sandbox.custody("k-file"), "p", &file, None).unwrap();
        finish_cluster_run("k-file", JobState::Done).unwrap();
        assert!(sandbox.records("run_started", "k-file").is_empty());
        assert_eq!(crate::jobs::read_state("k-file").unwrap(), JobState::Done);
        sandbox.verify().await;
    }
}

#[cfg(test)]
mod custody_tests {
    use super::{ClusterSettings, ClusterSource, file_source, submit_and_follow};
    use crate::run_record::test_support::Sandbox;

    /// Write the fake kubectl `script` to `path`, executable, and wait until
    /// it runs: another test thread that forked while the script was open
    /// for writing holds that descriptor until its child execs, and running
    /// the script meanwhile fails with ETXTBSY. One probe run that succeeds
    /// proves no such copy is left. A script exits at once when
    /// `FAKE_KUBECTL_PROBE` is set.
    #[cfg(unix)]
    fn install_kubectl(path: &std::path::Path, script: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, script).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        for attempt in 0.. {
            match std::process::Command::new(path)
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
    }

    /// Settings that submit with the kubectl at `kubectl`, and `extra`.
    fn settings_with(kubectl: &std::path::Path, extra: &[(&str, &str)]) -> ClusterSettings {
        ClusterSettings::from_lookup(|key| {
            if let Some((_, value)) = extra.iter().find(|(k, _)| *k == key) {
                return Some(value.to_string());
            }
            match key {
                "BLUT_K8S_IMAGE" => Some("cookbook:1".into()),
                "BLUT_K8S_NAMESPACE" => Some("blut".into()),
                "BLUT_KUBECTL" => Some(kubectl.display().to_string()),
                "BLUT_K8S_PICKUP_SECS" => Some("60".into()),
                _ => None,
            }
        })
        .unwrap()
    }

    /// A plan whose one node reads `path`.
    fn compiled(
        path: &std::path::Path,
    ) -> Option<
        std::result::Result<crate::framework::plan::CompiledPlan, crate::framework::RecipeError>,
    > {
        Some(Ok(
            crate::framework::plan::CompiledPlan::args_only_for_test(
                serde_json::json!({}),
                vec![serde_json::json!({ "data": path })],
                Vec::new(),
            ),
        ))
    }

    /// K8S-1: a recipe file's name and its stem went to the cluster
    /// (`planSource.inline.filename`, the plan's `metadata.name`), and no
    /// judge read them; nor the text of the settings the manifest carries.
    /// The cluster gets `plan.<ext>` and `plan-<job>`, the local name never;
    /// and the settings' words are judged with the launch, so a namespace,
    /// an image path or a store that names what is not Open refuses it.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_k8s_launch_sends_no_file_name_and_judges_its_settings() {
        let sandbox = Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
        let kubectl = sandbox.root().join("kubectl");
        let sent = sandbox.root().join("sent.json");
        install_kubectl(
            &kubectl,
            &format!(
                r#"#!/bin/sh
[ -n "$FAKE_KUBECTL_PROBE" ] && exit 0
case "$*" in
  *current-context*) echo test ;;
  *api-resources*) echo blutplans.blut.lamquant.dev ;;
  *create*) cat > '{sent}'; echo blutplan/p ;;
  *"get blutplan"*) echo '{{"status":{{"phase":"Succeeded"}}}}' ;;
esac
exit 0
"#,
                sent = sent.display()
            ),
        );
        let open = sandbox.root().join("open").join("run.edf");
        let content = serde_json::json!({ "name": "p", "nodes": [] }).to_string();
        submit_and_follow(
            settings_with(&kubectl, &[]),
            "tuh_patient_007",
            file_source("tuh_patient_007.json", content.clone(), None),
            compiled(&open),
            false,
            None,
        )
        .await
        .expect("the fake cluster runs the plan");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sent).unwrap()).unwrap();
        let text = manifest.to_string();
        assert!(!text.contains("tuh_patient"), "{text}");
        assert_eq!(
            manifest["spec"]["planSource"]["inline"]["filename"],
            "plan.json"
        );
        assert!(
            manifest["metadata"]["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("plan-")),
            "{text}"
        );

        judge.restrict("ward");
        judge.restrict("s3://ward-bucket");
        for (key, value) in [
            ("BLUT_K8S_NAMESPACE", "ward-7"),
            ("BLUT_K8S_IMAGE", "registry.example/ward-7/cookbook:1"),
            ("BLUT_K8S_STORE", "s3://ward-bucket/out"),
            ("BLUT_K8S_STORE", "/pod/ward-7/out"),
        ] {
            let refused = submit_and_follow(
                settings_with(&kubectl, &[(key, value)]),
                "p",
                file_source("p.json", content.clone(), None),
                compiled(&open),
                false,
                None,
            )
            .await
            .expect_err("settings that name what is not Open are refused")
            .to_string();
            assert!(refused.contains("cannot place"), "{key}={value}: {refused}");
        }
        assert_eq!(crate::jobs::list_jobs().unwrap().len(), 1, "no job minted");
        // An image digest is the registry's: it is not judged as a hash.
        submit_and_follow(
            settings_with(
                &kubectl,
                &[(
                    "BLUT_K8S_IMAGE",
                    "registry.example/team/cookbook@sha256:\
                     0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                )],
            ),
            "p",
            file_source("p.json", content, None),
            compiled(&open),
            false,
            None,
        )
        .await
        .expect("a digest-pinned image is placed");
        let judged: Vec<String> = judge
            .judged()
            .into_iter()
            .filter(|(origin, _)| *origin == crate::custody::Origin::Cluster)
            .map(|(_, value)| value.to_string())
            .collect();
        assert!(
            judged
                .iter()
                .any(|v| v.contains("\"team\"") && !v.contains("sha256")),
            "{judged:?}"
        );
    }

    /// K8S-2: once `kubectl create` returned, nothing reached the cluster
    /// again: a job tightened or revoked while its plan ran kept running
    /// there, and the operator retried it. The follower asks the job's
    /// effective custody before each status read, and deletes the plan as
    /// soon as the job is not Open; the job ends Cancelled.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_k8s_plan_is_deleted_when_its_job_stops_being_open() {
        let sandbox = Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
        let kubectl = sandbox.root().join("kubectl");
        let calls = sandbox.root().join("calls.log");
        let gets = sandbox.root().join("gets");
        let jobs = crate::paths::jobs_dir().unwrap();
        // What a sweep appends when it revokes the job.
        let revoked = serde_json::to_string(&crate::custody::LogEntry::Revoked {
            at_unix: 1,
            epoch: 9,
            reasons: vec![crate::custody::Reason {
                code: crate::custody::ReasonCode::RestrictedRecord,
                origin: None,
                pointer: String::new(),
            }],
        })
        .unwrap();
        // The first status read revokes the job and reports it running; the
        // third reports it done, so a follower that never asks ends.
        install_kubectl(
            &kubectl,
            &format!(
                r#"#!/bin/sh
[ -n "$FAKE_KUBECTL_PROBE" ] && exit 0
echo "$*" >> '{calls}'
case "$*" in
  *current-context*) echo test ;;
  *api-resources*) echo blutplans.blut.lamquant.dev ;;
  *create*) cat > /dev/null; echo blutplan/p ;;
  *"get blutplan"*)
    echo x >> '{gets}'
    n=$(wc -l < '{gets}')
    if [ "$n" -eq 1 ]; then
      for d in '{jobs}'/*/; do printf '%s
' '{revoked}' >> "$d/custody.log.jsonl"; done
    fi
    if [ "$n" -ge 3 ]; then echo '{{"status":{{"phase":"Succeeded"}}}}'
    else echo '{{"status":{{"phase":"Running"}}}}'; fi ;;
esac
exit 0
"#,
                calls = calls.display(),
                gets = gets.display(),
                jobs = jobs.display(),
            ),
        );
        let open = sandbox.root().join("open").join("run.edf");
        let refused = submit_and_follow(
            settings_with(&kubectl, &[]),
            "p",
            file_source(
                "p.json",
                serde_json::json!({ "name": "p", "nodes": [] }).to_string(),
                None,
            ),
            compiled(&open),
            false,
            None,
        )
        .await
        .expect_err("a revoked job's plan does not run on")
        .to_string();
        assert!(refused.contains("no longer Open"), "{refused}");
        assert!(refused.contains("deleted"), "{refused}");
        let calls = std::fs::read_to_string(&calls).unwrap();
        assert!(
            calls.lines().any(|line| line.contains("delete blutplan")),
            "{calls}"
        );
        let listed = crate::jobs::list_jobs().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(
            crate::jobs::read_state(&listed[0].id).unwrap(),
            crate::jobs::JobState::Cancelled
        );
    }

    /// L1: the follower asked `is_open` (the in-memory flag and the job's
    /// log) before each status read, so a restriction committed in the
    /// registry whose sweep had not run (or failed) moved the restriction
    /// epoch but left the log Open, and the plan ran on. The follower asks
    /// what every other off-box point asks, `check_before_leaving`: the
    /// epoch moved, the job is judged again, and the plan is deleted.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_k8s_plan_is_deleted_when_the_registry_restricts_its_job_without_a_sweep() {
        let sandbox = Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
        let kubectl = sandbox.root().join("kubectl");
        let calls = sandbox.root().join("calls.log");
        let gets = sandbox.root().join("gets");
        let go = sandbox.root().join("go");
        // The first status read waits until the test has restricted the
        // job's read in the registry (no sweep, so its log stays Open); the
        // third reports it done, so a follower that never asks ends.
        install_kubectl(
            &kubectl,
            &format!(
                r#"#!/bin/sh
[ -n "$FAKE_KUBECTL_PROBE" ] && exit 0
echo "$*" >> '{calls}'
case "$*" in
  *current-context*) echo test ;;
  *api-resources*) echo blutplans.blut.lamquant.dev ;;
  *create*) cat > /dev/null; echo blutplan/p ;;
  *"get blutplan"*)
    echo x >> '{gets}'
    n=$(wc -l < '{gets}')
    if [ "$n" -eq 1 ]; then
      i=0
      while [ ! -e '{go}' ] && [ "$i" -lt 600 ]; do sleep 0.05; i=$((i+1)); done
    fi
    if [ "$n" -ge 3 ]; then echo '{{"status":{{"phase":"Succeeded"}}}}'
    else echo '{{"status":{{"phase":"Running"}}}}'; fi ;;
esac
exit 0
"#,
                calls = calls.display(),
                gets = gets.display(),
                go = go.display(),
            ),
        );
        let ward = sandbox.root().join("restricted-later");
        let read = ward.join("run.edf");
        let restrict = {
            let (judge, gets, go, ward) = (judge.clone(), gets.clone(), go.clone(), ward.clone());
            std::thread::spawn(move || {
                for _ in 0..600 {
                    if gets.exists() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                // A registry write: the restriction commits and the epoch
                // moves; nothing writes the job's log.
                judge.restrict(ward.display().to_string());
                judge.bump_epoch();
                std::fs::write(&go, b"").unwrap();
            })
        };
        let refused = submit_and_follow(
            settings_with(&kubectl, &[]),
            "p",
            file_source(
                "p.json",
                serde_json::json!({ "name": "p", "nodes": [] }).to_string(),
                None,
            ),
            compiled(&read),
            false,
            None,
        )
        .await;
        restrict.join().unwrap();
        let refused = refused
            .expect_err("a job its registry restricted does not run on")
            .to_string();
        assert!(refused.contains("no longer Open"), "{refused}");
        let calls = std::fs::read_to_string(&calls).unwrap();
        assert!(
            calls.lines().any(|line| line.contains("delete blutplan")),
            "{calls}"
        );
    }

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

    /// A k8s file launch persisted the custody word and a launch-args file
    /// a later export re-read, not what it judged (X17). It is judged over
    /// everything it gives the plan (the file's text, its `--args`, every
    /// node it compiles to here): one whose node reads a restricted record
    /// is refused before any job exists, and an Open one records its
    /// custody, with every input it judged, before anything else.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_k8s_file_launch_persists_what_it_judged() {
        use std::os::unix::fs::PermissionsExt;
        let sandbox = Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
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
        let compiled = |path: &std::path::Path| {
            Some(Ok(
                crate::framework::plan::CompiledPlan::args_only_for_test(
                    serde_json::json!({}),
                    vec![serde_json::json!({ "data": path })],
                    Vec::new(),
                ),
            ))
        };
        let ward = sandbox.root().join("ward");
        judge.restrict(ward.display().to_string());
        let in_ward = ward.join("rec.edf");
        let refused = submit_and_follow(
            settings(),
            "p",
            naming(&in_ward),
            compiled(&in_ward),
            false,
            None,
        )
        .await
        .expect_err("a restricted cluster launch is refused")
        .to_string();
        assert!(refused.contains("cannot place 'p'"), "{refused}");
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
            compiled(&later),
            false,
            None,
        )
        .await
        .expect("the fake cluster runs the plan");
        let jobs = crate::jobs::list_jobs().unwrap();
        assert_eq!(jobs.len(), 1);
        let dir = crate::paths::jobs_dir().unwrap().join(&jobs[0].id);
        let record = crate::custody::record::read_record(&dir)
            .unwrap()
            .expect("a k8s launch records its custody");
        assert_eq!(record.verdict, blut_types::trust::VerdictWord::Open);
        let inputs = crate::custody::record::read_inputs(&dir, &record).unwrap();
        let text = serde_json::to_string(&inputs.inputs).unwrap();
        assert!(text.contains(&later.display().to_string()), "{text}");
        let origins: Vec<_> = inputs.inputs.iter().map(|e| e.origin.clone()).collect();
        for origin in [
            crate::custody::Origin::Cluster,
            crate::custody::Origin::Node { id: "0".into() },
        ] {
            assert!(origins.contains(&origin), "{origins:?}");
        }
        assert!(
            !dir.join(crate::jobs::LAUNCH_ARGS_FILE).exists(),
            "no launch writes the legacy launch-args file"
        );
    }
}

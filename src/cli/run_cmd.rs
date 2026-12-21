// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut run`: run a host command, or a command DAG file, as a plan
//! (general runner, #137).
//!
//! - `blut run FILE.toml [--dry-run]` lowers the file
//!   ([`dag_file::lower_file`]) and launches it as `plan run` launches a
//!   PlanSpec: through the same typecheck, the same launcher, with
//!   `planspec.json` and `launch.json` in the job directory. A failed node
//!   stops only the nodes that depend on it unless `--fail-fast` is given.
//! - `blut run -- PROGRAM [ARGS...]` runs one command node in the current
//!   directory, fail-fast, and exits with the command's own exit code when it
//!   fails.
//!
//! Hidden options of the single-command form (0.4 scheduling track, S4-env):
//!
//! - `--env-pass NAME` and `--env-pass-prefix PREFIX` (both repeatable) pass
//!   variables from the launching environment on top of the base ones. A
//!   prefix is expanded here, against this environment, into the names it
//!   matches, so only names reach `plan.json`; `plan resume` reads the values
//!   again from its own environment. Credentials and BLUT's own variables
//!   (`secret_names::is_secret_env_name`) and values holding a URL with a
//!   password never pass: naming one with `--env-pass` exits 2, a prefix
//!   skips it. A variable exported empty passes as set and empty.
//! - `--label LABEL` names the node in graphs and queue views.
//! - `--log-max-bytes N` (bytes, or a size such as `16M`) caps each of the
//!   node's logs.
//!
//! `--shared-cache` (hidden, 0.4) looks nodes up in the global cache first
//! and writes their results there, as `blut plan run SPEC --shared-cache`
//! does, so a second `blut run` hits without a remote tier.
//!
//! `--pool NAME` is the job's pool: every node takes one slot of it. With
//! `--needs`, `--needs X --pool P` is `--needs X,pool=P`; in a DAG file a
//! node with needs of its own (or from `[defaults]`) gets the slot added, and
//! a node that already names pool P keeps its own slot count. Each node holds
//! its slot while it runs, so a one-slot pool runs the job's nodes one at a
//! time.
//!
//! Every command's output is copied to this process's own stdout and stderr
//! as it arrives, as well as to the logs (`blut logs JOB` reads them again);
//! stdin stays closed. With `--json` both streams are copied to stderr, so
//! stdout holds only the run result. This holds for a DAG file too.
//! `--attach`, which turned the copy on before it was the default, is still
//! accepted.
//!
//! Exit codes: 0 ok; 1 a node failed (the single-command form: the command's
//! code); 2 a usage or spec error; 75 a node not admitted within `--wait`;
//! 130 cancelled.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};

use super::exit::{self, CliExit, EXIT_USAGE};
use super::launch_options::{LaunchFlags, LaunchOptions};
use crate::commands::dag_file;
use crate::commands::spec::CommandSpec;
use crate::commands::stage::{
    CommandStage, attach_output, attach_output_to_stderr, command_exit_code,
};
use crate::framework::PlanError;
use crate::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use crate::framework::stage::Stage;
use crate::jobs::JobState;

// Exit code of a run stopped by `blut cancel` or Ctrl-C.
pub(crate) use super::exit::EXIT_INTERRUPTED as EXIT_CANCELLED;

/// The node id of the single-command form's one node.
const SINGLE_NODE_ID: &str = "run";

/// Arguments of `blut run`.
#[derive(clap::Args, Debug)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    pub launch: LaunchFlags,
    /// Print the PlanSpec instead of running it.
    #[arg(long)]
    pub dry_run: bool,
    /// Print the job id and its final state as JSON, on the last line of
    /// stdout. Not with `--dry-run`.
    #[arg(long, conflicts_with = "dry_run")]
    pub json: bool,
    /// Pass this variable from the launching environment to the command
    /// (repeatable). Credentials and BLUT's own variables are refused.
    #[arg(long = "env-pass", value_name = "NAME", hide = true)]
    pub env_pass: Vec<String>,
    /// Pass every variable whose name starts with this prefix (repeatable),
    /// except credentials and BLUT's own variables.
    #[arg(long = "env-pass-prefix", value_name = "PREFIX", hide = true)]
    pub env_pass_prefix: Vec<String>,
    /// Copy the commands' output to this terminal as well as to their logs.
    /// The default; accepted for scripts written before it was.
    #[arg(long, hide = true)]
    pub attach: bool,
    /// The node's label in graphs and queue views.
    #[arg(long, value_name = "LABEL", hide = true)]
    pub label: Option<String>,
    /// The most bytes each of the command's logs keeps (bytes, or a size
    /// such as 16M).
    #[arg(long, value_name = "N", hide = true, value_parser = parse_log_max_bytes)]
    pub log_max_bytes: Option<u64>,
    /// Look nodes up in the global cache first and store results there, as
    /// `blut plan run --shared-cache` does.
    #[arg(long, hide = true)]
    pub shared_cache: bool,
    /// A command DAG file (TOML) to run.
    #[arg(value_name = "FILE")]
    pub file: Option<PathBuf>,
    /// The command to run, given after `--`.
    #[arg(last = true, value_name = "COMMAND")]
    pub command: Vec<String>,
}

/// Run `blut run`.
pub(crate) async fn run(reg: &crate::framework::Catalog, args: RunArgs) -> Result<()> {
    let json = args.json;
    super::json_out::finish(json, run_job(reg, args).await)
}

/// [`run`]: `Some(job)` when it ran one.
async fn run_job(reg: &crate::framework::Catalog, args: RunArgs) -> Result<Option<String>> {
    let RunArgs {
        launch: mut flags,
        dry_run,
        json,
        env_pass,
        env_pass_prefix,
        attach: _,
        label,
        log_max_bytes,
        shared_cache,
        file,
        command,
    } = args;
    let node_options = NodeOptions {
        env_pass,
        env_pass_prefix,
        label,
        log_max_bytes,
    };
    let single = match (&file, command.is_empty()) {
        (Some(_), false) => {
            return Err(CliExit::new(
                EXIT_USAGE,
                "give a DAG file or a command after `--`, not both",
            ));
        }
        (None, true) => {
            return Err(CliExit::new(
                EXIT_USAGE,
                "nothing to run: give a command DAG file (`blut run FILE.toml`) or a command \
                 (`blut run -- PROGRAM [ARGS...]`)",
            ));
        }
        (Some(_), true) => false,
        (None, false) => true,
    };
    if !single && node_options.given() {
        return Err(CliExit::new(
            EXIT_USAGE,
            "--env-pass, --env-pass-prefix, --label and --log-max-bytes apply to \
             `blut run -- COMMAND`; a DAG file sets them per node",
        ));
    }
    let mut spec = match &file {
        Some(path) => dag_file::lower_file(path),
        None => {
            let env_pass = passed_names(
                &node_options.env_pass,
                &node_options.env_pass_prefix,
                std::env::vars_os(),
            )
            .map_err(|e| CliExit::new(EXIT_USAGE, e))?;
            single_command_plan(command, env_pass, &node_options)
        }
    }
    .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;

    // A DAG file keeps going past a failed node unless --fail-fast; the
    // single-command form has one node, so nothing could keep going.
    if single {
        flags.keep_going = false;
        flags.fail_fast = true;
    } else if !flags.fail_fast {
        flags.keep_going = true;
    }
    let launch = LaunchOptions::from_flags(&flags).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    if let Some(needs) = &launch.default_needs {
        dag_file::apply_default_needs(&mut spec, needs)
            .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    }
    add_launch_pools(&mut spec, &flags.pools);

    // The gate `plan check`, `plan publish` and `plan run` use: what runs is
    // what typechecked.
    let text = serde_json::to_string(&spec).context("encode the PlanSpec")?;
    let accepted = super::plan_check::check(reg, &text).map_err(|e| CliExit::new(EXIT_USAGE, e))?;
    if dry_run {
        println!("{}", serde_json::to_string_pretty(&accepted.spec)?);
        return Ok(None);
    }
    let node_ids = node_ids(&accepted.spec);
    let name = accepted.spec.name.clone();
    let launch = launch.with_resume_spec(accepted.spec.clone()).resolve()?;
    // The run is in the foreground: show what the commands print as they
    // print it. `--json` keeps stdout for the run result.
    let _attached = if json {
        attach_output_to_stderr()
    } else {
        attach_output()
    };
    let result = super::recipe::launch_compiled_plan(
        reg,
        &name,
        accepted.plan,
        None,
        None,
        shared_cache,
        crate::config::launcher::LaunchTarget::Local,
        None,
        false,
        false,
        crate::tenant::Tenant::default(),
        None,
        launch,
    )
    .await;
    match result {
        Ok(job_id) => {
            if json {
                eprintln!("done {job_id}");
            } else {
                println!("done {job_id}");
            }
            Ok(Some(job_id))
        }
        Err(err) => {
            report_failed_nodes(&err, &node_ids);
            Err(run_exit(err, single))
        }
    }
}

/// `--pool` is the job's pool (#194): every node that declares needs, its
/// own or `--needs`, gets one slot of each `--pool` it does not already name.
/// A node that declares none takes the launch default, which
/// [`LaunchOptions::resolve`] builds from `--needs` and the pools, so it
/// needs nothing here. A node that names the pool keeps its own count.
fn add_launch_pools(spec: &mut PlanSpec, pools: &[String]) {
    for needs in spec.nodes.iter_mut().filter_map(|node| node.needs.as_mut()) {
        for pool in pools {
            needs.pools.entry(pool.clone()).or_insert(1);
        }
    }
}

/// The single-command form's options for its one node.
#[derive(Debug, Default)]
struct NodeOptions {
    env_pass: Vec<String>,
    env_pass_prefix: Vec<String>,
    label: Option<String>,
    log_max_bytes: Option<u64>,
}

impl NodeOptions {
    /// Whether any option was given.
    fn given(&self) -> bool {
        !self.env_pass.is_empty()
            || !self.env_pass_prefix.is_empty()
            || self.label.is_some()
            || self.log_max_bytes.is_some()
    }
}

/// `--log-max-bytes`: a byte count or a size (`16M`), above 0.
fn parse_log_max_bytes(text: &str) -> Result<u64, String> {
    match crate::containment::memsize::parse_memsize(text) {
        Some(0) => Err("0 would keep no log; give the most bytes a log keeps".into()),
        Some(bytes) => Ok(bytes),
        None => Err(format!(
            "'{text}' is not a size: give bytes, or a number with K, M or G"
        )),
    }
}

/// Whether a variable's value holds a URL with a password
/// (`scheme://user:pass@host`).
fn holds_url_password(value: &str) -> bool {
    value.match_indices("://").any(|(at, _)| {
        let authority = value[at + 3..]
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default();
        authority
            .split(char::is_whitespace)
            .next()
            .unwrap_or_default()
            .rsplit_once('@')
            .is_some_and(|(userinfo, _)| userinfo.contains(':'))
    })
}

/// The names `--env-pass` and `--env-pass-prefix` pass, from `vars` (the
/// launching environment): the named ones in order, then those a prefix
/// matches, sorted, each once.
///
/// The deny-list holds on top: `secret_names::is_secret_env_name` (credentials
/// and `BLUT_*`) and any value holding a URL with a password. A named variable
/// it catches is an error; a prefix skips one. A named variable that is unset
/// is kept by name, so a resume that has it passes it.
fn passed_names(
    names: &[String],
    prefixes: &[String],
    vars: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> Result<Vec<String>, String> {
    let vars: Vec<(String, String)> = vars
        .into_iter()
        .filter_map(|(name, value)| {
            Some((
                name.into_string().ok()?,
                value.to_string_lossy().into_owned(),
            ))
        })
        .collect();
    let value_of = |name: &str| {
        vars.iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    let mut passed: Vec<String> = Vec::new();
    for name in names {
        if name.is_empty() || name.contains(['=', '\0']) {
            return Err(format!("--env-pass '{name}' is not a variable name"));
        }
        if crate::secret_names::is_secret_env_name(name) {
            return Err(format!(
                "--env-pass {name}: BLUT never passes a credential or one of its own \
                 variables (BLUT_*) to a command"
            ));
        }
        if value_of(name).is_some_and(holds_url_password) {
            return Err(format!(
                "--env-pass {name}: its value holds a URL with a password, which BLUT never \
                 passes to a command"
            ));
        }
        if !passed.contains(name) {
            passed.push(name.clone());
        }
    }
    if prefixes.iter().any(String::is_empty) {
        return Err("--env-pass-prefix needs a prefix: an empty one matches everything".into());
    }
    let mut matched: Vec<&str> = Vec::new();
    for (name, value) in &vars {
        if !prefixes
            .iter()
            .any(|prefix| name.starts_with(prefix.as_str()))
        {
            continue;
        }
        if crate::secret_names::is_secret_env_name(name) || holds_url_password(value) {
            tracing::info!(
                "blut run: --env-pass-prefix does not pass {name}: a credential, or BLUT's own"
            );
            continue;
        }
        matched.push(name);
    }
    matched.sort_unstable();
    for name in matched {
        if !passed.iter().any(|p| p == name) {
            passed.push(name.to_string());
        }
    }
    Ok(passed)
}

/// The one-node plan of `blut run -- PROGRAM [ARGS...]`, run in the current
/// directory and named after the program, passing `env_pass` (checked by
/// [`passed_names`]).
fn single_command_plan(
    command: Vec<String>,
    env_pass: Vec<String>,
    options: &NodeOptions,
) -> Result<PlanSpec> {
    let cwd = std::env::current_dir().context("resolve the current directory")?;
    let name = command
        .first()
        .and_then(|program| Path::new(program).file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| SINGLE_NODE_ID.to_string());
    if options
        .label
        .as_deref()
        .is_some_and(|l| l.trim().is_empty())
    {
        return Err(anyhow!("--label is empty"));
    }
    let spec = CommandSpec::from_argv(SINGLE_NODE_ID, command, cwd)
        .with_env_pass(env_pass)
        .with_label(options.label.clone())
        .with_log_max_bytes(options.log_max_bytes);
    spec.validate().map_err(|e| anyhow!("{e}"))?;
    Ok(PlanSpec {
        name,
        nodes: vec![SpecNode::new(
            CommandStage::NAME,
            serde_json::to_value(&spec).context("encode the command")?,
        )],
        edges: Vec::new(),
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    })
}

/// Each node's id, by plan index.
fn node_ids(spec: &PlanSpec) -> Vec<String> {
    spec.nodes
        .iter()
        .map(|node| {
            node.args
                .get("node_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?")
                .to_string()
        })
        .collect()
}

/// Name the failed nodes by id on stderr. A command DAG's plan index is the
/// node's executor index (see `dag_file`), so the ids line up.
fn report_failed_nodes(err: &anyhow::Error, node_ids: &[String]) {
    let id = |idx: usize| node_ids.get(idx).map_or("?", String::as_str);
    for cause in err.chain() {
        match cause.downcast_ref::<PlanError>() {
            Some(PlanError::NodesFailed { failed, not_run }) => {
                for (idx, _) in failed {
                    eprintln!("failed  node {idx} ({})", id(*idx));
                }
                if *not_run > 0 {
                    eprintln!("not run {not_run} node(s) that depend on a failed one");
                }
                return;
            }
            Some(PlanError::StageFailed { idx, .. }) => {
                eprintln!("failed  node {idx} ({})", id(*idx as usize));
                return;
            }
            _ => {}
        }
    }
}

/// The exit code of a failed `blut run` (see the module docs).
fn run_exit(err: anyhow::Error, single: bool) -> anyhow::Error {
    let err = exit::plan_exit(err);
    if exit::cli_exit_in(&err).is_some() {
        return err;
    }
    if cancelled(&err) {
        return CliExit::wrap(EXIT_CANCELLED, err);
    }
    if single
        && let Some(code) = command_exit_code(&err)
        && code > 0
    {
        return CliExit::wrap(code, err);
    }
    err
}

/// Whether `err` is a cancelled plan: the predicate that records the job as
/// cancelled.
fn cancelled(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<PlanError>())
        .any(|error| super::recipe::terminal_for_error(error).0 == JobState::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::StageError;

    fn stage_failed(source: StageError) -> anyhow::Error {
        anyhow::Error::from(PlanError::StageFailed {
            idx: 0,
            stage: "command".into(),
            source,
        })
        .context("plan execution failed")
    }

    #[test]
    fn exit_codes_follow_the_failure() {
        let exited = || {
            stage_failed(StageError::Backend(anyhow::Error::new(
                crate::commands::stage::CommandExited::new(7),
            )))
        };
        assert_eq!(exit::exit_code_of(&run_exit(exited(), true)), 7);
        assert_eq!(
            exit::exit_code_of(&run_exit(exited(), false)),
            1,
            "a DAG file exits 1 for a failed node"
        );
        let nodes_failed = anyhow::Error::from(PlanError::NodesFailed {
            failed: vec![(1, "command".into())],
            not_run: 2,
        });
        assert_eq!(exit::exit_code_of(&run_exit(nodes_failed, false)), 1);
        assert_eq!(
            exit::exit_code_of(&run_exit(stage_failed(StageError::Cancelled), true)),
            EXIT_CANCELLED
        );
        let cancelled = anyhow::Error::from(PlanError::Cancelled);
        assert_eq!(
            exit::exit_code_of(&run_exit(cancelled, false)),
            EXIT_CANCELLED
        );
        let held = anyhow::Error::from(PlanError::NotAdmitted {
            node_idx: 0,
            stage: "command".into(),
            waited: std::time::Duration::ZERO,
            holds: Vec::new(),
        });
        assert_eq!(exit::exit_code_of(&run_exit(held, true)), 75);
    }

    fn plan_of(command: &[&str], env_pass: &[&str], options: &NodeOptions) -> Result<PlanSpec> {
        single_command_plan(
            command.iter().map(|s| s.to_string()).collect(),
            env_pass.iter().map(|s| s.to_string()).collect(),
            options,
        )
    }

    #[test]
    fn the_single_command_plan_runs_in_the_current_directory() {
        let spec = plan_of(&["/usr/bin/env", "true"], &[], &NodeOptions::default()).unwrap();
        assert_eq!(spec.name, "env");
        assert_eq!(spec.nodes.len(), 1);
        assert_eq!(spec.nodes[0].stage, "command");
        let command: CommandSpec = serde_json::from_value(spec.nodes[0].args.clone()).unwrap();
        assert_eq!(command.cwd, std::env::current_dir().unwrap());
        assert_eq!(command.node_id, SINGLE_NODE_ID);
        assert!(plan_of(&[""], &[], &NodeOptions::default()).is_err());
    }

    #[test]
    fn the_node_options_reach_the_node_and_only_names_are_recorded() {
        let options = NodeOptions {
            label: Some("build".into()),
            log_max_bytes: Some(16 << 20),
            ..NodeOptions::default()
        };
        let spec = plan_of(&["true"], &["CARGO_HOME", "RUSTC_WRAPPER"], &options).unwrap();
        let args = &spec.nodes[0].args;
        assert_eq!(args["label"], "build");
        assert_eq!(args["log_max_bytes"], 16 << 20);
        assert_eq!(
            args["env_pass"],
            serde_json::json!(["CARGO_HOME", "RUSTC_WRAPPER"])
        );
        assert!(args.get("env").is_none(), "no values: {args}");
        let empty_label = NodeOptions {
            label: Some(" ".into()),
            ..NodeOptions::default()
        };
        assert!(plan_of(&["true"], &[], &empty_label).is_err());
    }

    fn vars(pairs: &[(&str, &str)]) -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).into(), (*value).into()))
            .collect()
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_prefix_expands_to_names_and_skips_the_deny_list() {
        let env = vars(&[
            ("CARGO_HOME", "/home/u/.cargo"),
            ("CARGO_BUILD_JOBS", "8"),
            ("CARGO_REGISTRY_TOKEN", "x"),
            ("CARGO_NET_DSN", "x"),
            ("CARGO_PROXY", "http://user:pass@proxy:3128"),
            ("CARGOX", "the prefix is CARGO_"),
            ("RUSTC_WRAPPER", ""),
            ("BLUT_GHA_APP_KEY_B64", "x"),
            ("BLUT_TRIAL_ID", "t"),
            ("PATH", "/usr/bin"),
        ]);
        let passed = passed_names(&[], &names(&["CARGO_"]), env.clone()).unwrap();
        assert_eq!(passed, ["CARGO_BUILD_JOBS", "CARGO_HOME"]);
        // A prefix never expands to one of BLUT's own variables.
        assert!(
            passed_names(&[], &names(&["BLUT_"]), env.clone())
                .unwrap()
                .is_empty()
        );
        // Named ones first, in order; an empty value and an unset name pass by
        // name; nothing twice.
        let passed = passed_names(
            &names(&["RUSTC_WRAPPER", "SURELY_UNSET", "CARGO_HOME"]),
            &names(&["CARGO_", "RUSTC"]),
            env.clone(),
        )
        .unwrap();
        assert_eq!(
            passed,
            [
                "RUSTC_WRAPPER",
                "SURELY_UNSET",
                "CARGO_HOME",
                "CARGO_BUILD_JOBS"
            ]
        );
        assert!(passed_names(&[], &names(&[""]), env).is_err());
    }

    #[test]
    fn naming_a_denied_variable_is_refused() {
        let env = vars(&[
            ("DATABASE_URL", "postgres://app:hunter2@db/app"),
            ("MIRROR", "https://mirror.example/x@y"),
        ]);
        for name in [
            "BLUT_PARENT_LEASE",
            "BLUT_RUN_UID",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "CARGO_REGISTRY_TOKEN",
            "X_DSN",
            "SSH_AUTH_SOCK",
            "ACTIONS_RUNTIME_TOKEN",
            "DATABASE_URL",
            "A=B",
            "",
        ] {
            let err = passed_names(&names(&[name]), &[], env.clone()).unwrap_err();
            assert!(err.contains("--env-pass"), "{name}: {err}");
            assert!(!err.contains("hunter2"), "a value in the error: {err}");
        }
        assert_eq!(
            passed_names(&names(&["MIRROR"]), &[], env).unwrap(),
            ["MIRROR"]
        );
    }

    #[test]
    fn a_url_password_is_found_in_a_value() {
        for value in [
            "postgres://app:hunter2@db/app",
            "https://x-access-token:t@github.com/o/r.git",
            "a b redis://:pw@cache:6379",
        ] {
            assert!(holds_url_password(value), "{value}");
        }
        for value in [
            "https://example.com:8080/x@y",
            "ssh://git@github.com/o/r",
            "http://h/@x:y",
            "/usr/bin:/bin",
            "",
        ] {
            assert!(!holds_url_password(value), "{value}");
        }
    }

    #[test]
    fn the_log_cap_takes_bytes_or_a_size() {
        assert_eq!(parse_log_max_bytes("4096"), Ok(4096));
        assert_eq!(parse_log_max_bytes("16M"), Ok(16 << 20));
        assert!(parse_log_max_bytes("0").is_err());
        assert!(parse_log_max_bytes("lots").is_err());
    }
}

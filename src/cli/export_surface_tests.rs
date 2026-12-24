// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Every command is classified for the export boundary
//! (`blut::export::surfaces::CLI_COMMANDS`, docs/EXPORT_BOUNDARY.md §5.4): a
//! new command fails here until it is classified (an export, a local view, or
//! one that reads no tenant data), and an entry that names no command fails
//! too. Turning a local view into an export is then a reviewed edit of the
//! table, and the export matrix drives every export.

use crate::export::surfaces::{CLI_COMMANDS, Class, EXPORT_SURFACES};

/// Every leaf command path, by the words after `blut`.
fn leaves(cmd: &clap::Command, path: &str, out: &mut Vec<String>) {
    let subs: Vec<&clap::Command> = cmd
        .get_subcommands()
        .filter(|s| s.get_name() != "help")
        .collect();
    if subs.is_empty() && !path.is_empty() {
        out.push(path.to_string());
    }
    for sub in subs {
        let sub_path = if path.is_empty() {
            sub.get_name().to_string()
        } else {
            format!("{path} {}", sub.get_name())
        };
        leaves(sub, &sub_path, out);
    }
}

/// Whether `path`'s top command is built in this configuration.
fn in_this_build(path: &str) -> bool {
    let top = path.split(' ').next().unwrap_or_default();
    !super::discover::FEATURE_GATED.contains(&top)
        || super::command().find_subcommand(top).is_some()
}

#[test]
fn every_command_is_classified_for_the_export_boundary() {
    let mut cli = super::command();
    cli.build();
    let mut found = Vec::new();
    leaves(&cli, "", &mut found);
    let commands: Vec<&str> = CLI_COMMANDS
        .iter()
        .map(|(path, _)| path.split(" --").next().unwrap_or(path))
        .collect();
    let unclassified: Vec<&String> = found
        .iter()
        .filter(|leaf| !commands.contains(&leaf.as_str()))
        .collect();
    assert!(
        unclassified.is_empty(),
        "classify these commands in export::surfaces::CLI_COMMANDS: {unclassified:?}"
    );
    let stale: Vec<&&str> = commands
        .iter()
        .filter(|c| in_this_build(c) && !found.iter().any(|f| f == *c))
        .collect();
    assert!(
        stale.is_empty(),
        "CLI_COMMANDS names no such command: {stale:?}"
    );
    for (path, class) in CLI_COMMANDS {
        assert_eq!(
            CLI_COMMANDS.iter().filter(|(p, _)| p == path).count(),
            1,
            "{path} is listed twice"
        );
        // A flag entry names a flag of its command.
        if let Some((command, flag)) = path.split_once(" --")
            && in_this_build(command)
        {
            let mut cmd = &cli;
            for word in command.split(' ') {
                cmd = cmd.find_subcommand(word).expect("a listed command");
            }
            assert!(
                cmd.get_arguments().any(|a| a.get_long() == Some(flag)),
                "{command} has no --{flag}"
            );
        }
        if let Class::Export(surface) = class {
            assert!(EXPORT_SURFACES.contains(surface), "{path}: {surface:?}");
        }
    }
}

/// A planted command is caught: the walk sees every leaf.
#[test]
fn the_command_walk_finds_a_planted_leaf() {
    let planted = clap::Command::new("blut")
        .subcommand(clap::Command::new("lineage").subcommand(clap::Command::new("leak")));
    let mut found = Vec::new();
    leaves(&planted, "", &mut found);
    assert_eq!(found, ["lineage leak"]);
}

/// G12, the CLI's launch surface (the web sidecar's are driven by the
/// export matrix): `recipe run --require-open` refuses a launch whose node
/// argument names a restricted record in any form, or names what no store
/// knows (a hash, a job, a handle, a remote URL), with its own exit code and
/// before any job exists. The judge is the shipped one, over the stores of
/// the sandbox.
// The env lock must span the awaited launches: they read these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn every_launch_surface_refuses_every_form_and_an_unknown_reference() {
    use super::launcher_refusal_tests::{Sandbox, compile_probe, lock, registry};
    use sha2::Digest as _;
    let _lock = lock();
    let sandbox = Sandbox::new();
    let root = sandbox.dir.path();
    let ward = root.join("EEG Exports").join("ward 7");
    std::fs::create_dir_all(&ward).unwrap();
    let file = ward.join("night 1.edf");
    let bytes = b"restricted bytes";
    std::fs::write(&file, bytes).unwrap();
    let stores = crate::export::Stores::from_env().unwrap();
    std::fs::create_dir_all(stores.datasets.parent().unwrap()).unwrap();
    let datasets = crate::datasets_db::open_at(&stores.datasets).unwrap();
    crate::datasets_db::add(
        &datasets,
        &crate::datasets_db::DatasetRecord {
            id: "id-ward-night".into(),
            name: "ward-night".into(),
            kind: "edf".into(),
            source_path: file.clone(),
            sha256: faster_hex::hex_string(&sha2::Sha256::digest(bytes)),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: Some(serde_json::json!({ "clinical": true }).to_string()),
        },
    )
    .unwrap();
    // The probe writes its marker in an open root, so a launch is refused
    // for its form alone.
    let open = root.join("open");
    std::fs::create_dir_all(&open).unwrap();
    let open = std::fs::canonicalize(&open).unwrap();
    crate::custody::roots::add(
        &datasets,
        crate::custody::roots::RootKind::Path,
        open.to_str().unwrap(),
        None,
    )
    .unwrap();
    drop(datasets);
    let marker = open.join("ran").display().to_string();
    let p = file.display().to_string();
    let folder = ward.display().to_string();
    let mut forms = Vec::new();
    for p in [&p, &folder] {
        forms.extend([
            p.clone(),
            format!("--data={p}"),
            format!("data:{p}"),
            format!("-i{p}"),
            format!("@{p}"),
            format!("file://{p}"),
            format!("file:{p}"),
            format!("/{p}"),
            p.replace(' ', "%20"),
            p.replace(' ', "\\ "),
            format!(
                "{p}/../{}",
                std::path::Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
            ),
            format!("cd {p} && run"),
        ]);
    }
    forms.extend([
        "ward-night".to_string(),
        "dataset://ward-night".to_string(),
        // No store knows these.
        "9".repeat(64),
        "20990101-000000-000000001".to_string(),
        "run://20990101-000000-000000002".to_string(),
        "dataset://no-such-record".to_string(),
        "model://no-such-model@research/dev".to_string(),
        "https://example.invalid/export".to_string(),
    ]);
    let flags = crate::cli::launch_options::LaunchFlags {
        require_open: true,
        ..Default::default()
    };
    let mut not_refused = Vec::new();
    for form in &forms {
        let plan = compile_probe(serde_json::json!({ "marker": marker, "tag": form }))
            .expect("the probe compiles");
        let launched = super::recipe::launch_compiled_plan(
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
            crate::cli::launch_options::LaunchOptions::from_flags(&flags).unwrap(),
        )
        .await;
        match launched {
            Err(error) if crate::cli::exit_code_of(&error) == crate::cli::exit::EXIT_NOT_OPEN => {}
            other => not_refused.push(format!("{form:?}: {other:?}")),
        }
    }
    assert!(
        not_refused.is_empty(),
        "{} of {} launches were not refused:\n{}",
        not_refused.len(),
        forms.len(),
        not_refused.join("\n")
    );
    assert_eq!(forms.len(), 32);
    assert!(
        crate::jobs::list_jobs().unwrap().is_empty(),
        "no job directory is left"
    );
    assert!(!open.join("ran").exists(), "nothing ran");
    // An open launch through the same path runs: the refusals are the
    // forms', not the probe's.
    let plan = compile_probe(serde_json::json!({ "marker": marker, "tag": "open-tag" })).unwrap();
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
        crate::cli::launch_options::LaunchOptions::from_flags(&flags).unwrap(),
    )
    .await
    .expect("an open launch runs");
    assert!(open.join("ran").exists(), "the open launch ran");
}

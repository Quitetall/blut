// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The setup commands of docs/CLI_STANDARD.md, "Lifecycle commands":
//! `blut completions <shell>`, `blut man <dir>` and `blut config path|show`
//! (`blut doctor` is in [`super::doctor`]).
//!
//! BLUT's one user config file is the host broker config, `broker.toml`:
//! every other file under `~/.config/blut` is a store a command writes
//! (footprints, partitions, recipes). So `blut config` has `path` and
//! `show`, and no `set`: a key is set by editing the file.

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use clap::CommandFactory as _;
use serde::Serialize;

use super::Cli;
use super::exit::{CliExit, EXIT_FAILED};

/// `blut config path --json`.
pub(crate) const CONFIG_PATH_SCHEMA: &str = "blut.config-path/v1";
/// `blut config show --json`.
pub(crate) const CONFIG_SCHEMA: &str = "blut.config/v1";

/// Where `broker.toml` is looked for, as `blut config --help` prints it.
pub(crate) const CONFIG_PRECEDENCE: &str = "The file: $BLUT_BROKER_CONFIG, else \
     $XDG_CONFIG_HOME/blut/broker.toml, else ~/.config/blut/broker.toml.";

/// `blut config` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum ConfigCommand {
    /// Print where the config file is, and which setting chose it.
    Path {
        /// Print JSON (schema `blut.config-path/v1`).
        #[arg(long)]
        json: bool,
    },
    /// Print the config file, and whether it parses.
    ///
    /// Exits 1 when the file does not parse.
    Show {
        /// Print JSON (schema `blut.config/v1`).
        #[arg(long)]
        json: bool,
    },
}

/// Write the completion script for `shell` to stdout.
pub(crate) fn completions(shell: clap_complete::Shell) -> anyhow::Result<()> {
    let mut script = Vec::new();
    clap_complete::generate(shell, &mut Cli::command(), "blut", &mut script);
    write_until_closed(&mut std::io::stdout().lock(), &script)
        .context("writing the completion script to stdout")
}

/// Write `bytes` to `out`. A reader that closes the pipe early
/// (`blut completions zsh | head`) is not an error: `clap_complete::generate`
/// panicked on the broken pipe with exit 101.
fn write_until_closed(out: &mut impl std::io::Write, bytes: &[u8]) -> std::io::Result<()> {
    match out.write_all(bytes).and_then(|()| out.flush()) {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

/// Write `blut.1` and one page for each visible command (`blut-plan-run.1`)
/// into `dir`, creating it. Prints each file written, unless `quiet`.
pub(crate) fn man(dir: &Path, quiet: bool) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let written = write_man_pages(&super::command(), dir)?;
    if !quiet {
        for path in &written {
            println!("{}", path.display());
        }
    }
    Ok(())
}

/// The pages of `root` and its visible subcommands, written into `dir`.
pub(crate) fn write_man_pages(root: &clap::Command, dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    // Built first, so each subcommand carries the global flags it inherits
    // (a conflict with `--yes` names one) and its full usage line.
    let mut root = root.clone();
    root.build();
    let mut written = Vec::new();
    write_page(&root, root.get_name(), dir, &mut written)?;
    Ok(written)
}

fn write_page(
    cmd: &clap::Command,
    name: &str,
    dir: &Path,
    written: &mut Vec<PathBuf>,
) -> anyhow::Result<()> {
    let page = cmd.clone().name(name.to_string());
    let mut body = Vec::new();
    clap_mangen::Man::new(page)
        .render(&mut body)
        .with_context(|| format!("render the man page of {name}"))?;
    let path = dir.join(format!("{name}.1"));
    std::fs::write(&path, body).with_context(|| format!("write {}", path.display()))?;
    written.push(path);
    for sub in cmd
        .get_subcommands()
        .filter(|s| !s.is_hide_set() && s.get_name() != "help")
    {
        write_page(sub, &format!("{name}-{}", sub.get_name()), dir, written)?;
    }
    Ok(())
}

/// Where `broker.toml` is, and which setting chose it.
#[derive(Debug, Serialize)]
struct ConfigPath {
    /// The file; absent when no home directory is known.
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<PathBuf>,
    /// `BLUT_BROKER_CONFIG`, `XDG_CONFIG_HOME` or `default`.
    from: &'static str,
    /// Whether the file exists.
    exists: bool,
}

/// Which setting [`crate::paths::broker_config_path`] took the path from.
fn config_origin() -> &'static str {
    if std::env::var_os("BLUT_BROKER_CONFIG").is_some_and(|v| !v.is_empty()) {
        "BLUT_BROKER_CONFIG"
    } else if std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .is_some_and(|v| Path::new(&v).is_absolute())
    {
        "XDG_CONFIG_HOME"
    } else {
        "default"
    }
}

fn config_path() -> ConfigPath {
    let path = crate::paths::broker_config_path();
    ConfigPath {
        exists: path.as_deref().is_some_and(Path::is_file),
        path,
        from: config_origin(),
    }
}

/// `blut config show`: the file, whether it parses, and its keys as JSON.
#[derive(Debug, Serialize)]
struct ConfigShow {
    #[serde(flatten)]
    at: ConfigPath,
    /// Whether it parses (a missing file does: defaults apply).
    valid: bool,
    /// Why it does not parse.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// The file's text.
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    /// The file's tables and keys, when it is TOML.
    #[serde(skip_serializing_if = "Option::is_none")]
    config: Option<serde_json::Value>,
}

/// Run one `blut config` subcommand.
pub(crate) fn config(cmd: ConfigCommand) -> anyhow::Result<()> {
    match cmd {
        ConfigCommand::Path { json } => {
            let at = config_path();
            if json {
                super::json_out::emit(CONFIG_PATH_SCHEMA, &at)
            } else {
                match &at.path {
                    Some(path) => println!("{}", path.display()),
                    None => anyhow::bail!("no home directory; set $BLUT_BROKER_CONFIG"),
                }
                Ok(())
            }
        }
        ConfigCommand::Show { json } => {
            let at = config_path();
            let text = match &at.path {
                Some(path) if at.exists => Some(
                    std::fs::read_to_string(path)
                        .with_context(|| format!("read {}", path.display()))?,
                ),
                _ => None,
            };
            let (valid, error) = match crate::config::broker::load() {
                Ok(_) => (true, None),
                Err(e) => (false, Some(e.to_string())),
            };
            let config = text
                .as_deref()
                .and_then(|t| toml::from_str::<toml::Value>(t).ok())
                .and_then(|v| serde_json::to_value(v).ok());
            let show = ConfigShow {
                at,
                valid,
                error,
                text,
                config,
            };
            if json {
                super::json_out::emit(CONFIG_SCHEMA, &show)?;
            } else {
                print!("{}", render_show(&show));
            }
            if show.valid {
                Ok(())
            } else if json {
                Err(CliExit::silent(EXIT_FAILED))
            } else {
                Err(CliExit::coded(
                    super::exit::ErrorCode::Failed,
                    show.error.as_deref().unwrap_or("the config does not parse"),
                    Some("blut doctor".to_string()),
                    Some(vec!["blut".into(), "doctor".into()]),
                ))
            }
        }
    }
}

fn render_show(show: &ConfigShow) -> String {
    let shown = show
        .at
        .path
        .as_ref()
        .map_or_else(|| "broker.toml".to_string(), |p| p.display().to_string());
    match &show.text {
        None => format!(
            "# {shown} (from {}): no file; defaults apply\n",
            show.at.from
        ),
        Some(text) => {
            let mut out = format!("# {shown} (from {})\n", show.at.from);
            out.push_str(text);
            if !text.ends_with('\n') {
                out.push('\n');
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn man_pages_cover_every_visible_command_and_no_hidden_one() {
        let dir = tempfile::tempdir().unwrap();
        let written = write_man_pages(&Cli::command(), dir.path()).unwrap();
        let names: Vec<String> = written
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        for page in [
            "blut.1",
            "blut-doctor.1",
            "blut-config-show.1",
            "blut-plan-run.1",
        ] {
            assert!(names.iter().any(|n| n == page), "{page} not in {names:?}");
        }
        assert!(
            !names.iter().any(|n| n == "blut-node-exec.1"),
            "a hidden command got a page"
        );
        let top = std::fs::read_to_string(dir.path().join("blut.1")).unwrap();
        assert!(top.starts_with(".ie") || top.contains(".TH"), "{top}");
    }

    #[test]
    fn a_closed_pipe_ends_the_completion_script_quietly() {
        struct Closed;
        impl std::io::Write for Closed {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        struct Full;
        impl std::io::Write for Full {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        assert!(super::write_until_closed(&mut Closed, b"#compdef blut\n").is_ok());
        assert!(super::write_until_closed(&mut Full, b"#compdef blut\n").is_err());
    }

    #[test]
    fn completions_name_the_lifecycle_commands() {
        for shell in [
            clap_complete::Shell::Bash,
            clap_complete::Shell::Zsh,
            clap_complete::Shell::Fish,
            clap_complete::Shell::Elvish,
            clap_complete::Shell::PowerShell,
        ] {
            let mut out = Vec::new();
            clap_complete::generate(shell, &mut Cli::command(), "blut", &mut out);
            let text = String::from_utf8(out).unwrap();
            assert!(text.contains("doctor"), "{shell}: no doctor");
            assert!(text.contains("completions"), "{shell}: no completions");
        }
    }

    #[test]
    fn a_missing_file_shows_that_defaults_apply() {
        let show = ConfigShow {
            at: ConfigPath {
                path: Some(PathBuf::from("/x/broker.toml")),
                from: "default",
                exists: false,
            },
            valid: true,
            error: None,
            text: None,
            config: None,
        };
        assert_eq!(
            render_show(&show),
            "# /x/broker.toml (from default): no file; defaults apply\n"
        );
    }
}

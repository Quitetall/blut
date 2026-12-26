// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-web` binary — reached as `blut web` via the engine's external
//! subcommand dispatch (ADR 0083). Custody: binding beyond loopback REQUIRES
//! the ADR-0095 token store; without one the server refuses (fail-closed),
//! never an open box on a network interface.
//!
//! `--workspace DIR` turns on the 0.5 plan editor (docs/GUI.md), which can
//! write files and start runs: it stays on loopback unless
//! `--allow-remote-gui` is given with a token store and an https
//! `--public-origin`, and every GUI request needs the launch token this
//! prints (or a store token). `blut-web comfy …` are the ComfyUI commands.
//!
//! `--computer` turns on the Computer page's controls without the editor
//! (who has this machine's GPU; docs/GUI.md), loopback only, with a launch
//! token of its own. `blut-web open` starts a server with it when none is
//! up and opens the page in the browser.

use std::process::ExitCode;

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "blut-web",
    about = "BLUT web sidecar (read-only views; the plan editor with --workspace)",
    args_conflicts_with_subcommands = true
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    serve: Serve,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// ComfyUI: import and export workflows, and run a prompt on a ComfyUI
    /// server (docs/GUI.md §5).
    Comfy {
        #[command(subcommand)]
        cmd: blut_web::gui::comfy::cli::ComfyCommand,
    },
    /// Open the Computer page (who has this machine's GPU) in the browser,
    /// starting `blut-web --computer` first when nothing serves the address.
    Open(blut_web::host::open::OpenArgs),
}

#[derive(clap::Args, Debug)]
struct Serve {
    /// Bind address. Non-loopback requires --tokens (fail-closed).
    #[arg(long, default_value = "127.0.0.1:7838")]
    bind: std::net::SocketAddr,
    /// Path to the ADR-0095 token store (`web-tokens.toml`). Defaults to
    /// `$XDG_CONFIG_HOME/blut/web-tokens.toml` when present.
    #[arg(long)]
    tokens: Option<std::path::PathBuf>,
    /// CLI binary the exec bridge shells out to for mutations. Recipe
    /// launches need a cookbook binary (only it knows the recipes) — point
    /// this at yours (e.g. `--cli lqt`). With --workspace it is resolved
    /// once at start-up to the file it names, symlinks followed (a path from
    /// the directory blut-web starts in, a bare name on PATH, absolute
    /// entries only), and must resolve, outside the workspace. Without it,
    /// the exec bridge starts it by the name given, as in 0.4.
    #[arg(long, default_value = "blut")]
    cli: std::path::PathBuf,
    /// The rbac audit log every mutation is enforced against (allow AND deny
    /// rows, written before dispatch). Default: `$XDG_STATE_HOME/blut/audit.jsonl`.
    #[arg(long)]
    audit: Option<std::path::PathBuf>,
    /// Shared ADR-0094 trigger bindings. Defaults to `$BLUT_TRIGGERS` or
    /// `$XDG_CONFIG_HOME/blut/triggers.toml`; an absent default disables webhook routes.
    #[arg(long)]
    triggers: Option<std::path::PathBuf>,
    /// Turn on the plan editor (docs/GUI.md), reading and writing files in
    /// this directory only. It checks and runs plans through `--cli`, and is
    /// opened with the launch URL this prints (or writes, when stderr is not
    /// a terminal).
    #[arg(long)]
    workspace: Option<std::path::PathBuf>,
    /// Let the editor be used from another machine. Needs --workspace,
    /// --tokens and an https --public-origin; without it the editor serves
    /// loopback only. Refused with --computer alone: the Computer page
    /// without the editor serves this machine only, never through a proxy.
    #[arg(long)]
    allow_remote_gui: bool,
    /// The https://HOST[:PORT] browsers reach the editor by, through a TLS
    /// proxy. Needs --allow-remote-gui.
    #[arg(long, requires = "workspace")]
    public_origin: Option<String>,
    /// The `blut-dsl` binary the editor evaluates `.star` files with,
    /// resolved like --cli. Not found, `.star` files are not evaluated.
    #[arg(long, default_value = "blut-dsl")]
    dsl: std::path::PathBuf,
    /// Turn on the Computer page's controls (`/host`: take the GPU from
    /// training, or give it back) without the editor. Loopback only, and for
    /// this machine only: never put a proxy in front of it, and it takes no
    /// --allow-remote-gui. The page is opened with the launch URL this
    /// writes, as the editor's is. With --workspace they are on already.
    #[arg(long)]
    computer: bool,
}

#[tokio::main]
async fn main() -> Result<ExitCode> {
    let Args { command, serve } = Args::parse();
    let filter =
        || tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    match command {
        Some(Command::Comfy { cmd }) => {
            // A `comfy` command prints its result on stdout: logs go to stderr.
            tracing_subscriber::fmt()
                .with_env_filter(filter())
                .with_writer(std::io::stderr)
                .init();
            return Ok(blut_web::gui::comfy::cli::main(cmd).await);
        }
        Some(Command::Open(args)) => {
            let audit = default_audit_path();
            return blut_web::host::open::run(args, audit)
                .await
                .map(|()| ExitCode::SUCCESS);
        }
        None => {}
    }
    tracing_subscriber::fmt().with_env_filter(filter()).init();
    run_server(serve).await.map(|()| ExitCode::SUCCESS)
}

async fn run_server(args: Serve) -> Result<()> {
    // Before anything else: other machines may use the editor's server,
    // never the Computer page alone, whose guard takes loopback names only
    // (a proxy on this machine would get round it) and whose page shows its
    // owner everything (docs/GUI.md §8).
    if args.allow_remote_gui && args.workspace.is_none() {
        bail!(
            "refusing --allow-remote-gui without --workspace: the Computer page alone \
             (--computer) serves this machine only, and must not be put behind a proxy. To \
             use it from another machine, start the editor: --workspace DIR \
             --allow-remote-gui --tokens FILE --public-origin https://HOST"
        );
    }
    // With the GUI, `--cli` is resolved once, before anything listens
    // (docs/GUI.md §2, item 8): the exec bridge and the editor's runs then
    // start the same file, whatever directory they start it in. Without
    // it there is no workspace to keep the CLI out of, and the bridge
    // starts it by the name given, as in 0.4: looked up each time it
    // starts, so an upgrade that points a symlink at a new version
    // (Homebrew, a Nix profile, update-alternatives) is followed without a
    // restart.
    let cli = match (blut_web::program::resolve_here(&args.cli), &args.workspace) {
        (Ok(cli), Some(_)) => cli,
        (Err(e), Some(_)) => bail!("--cli {}: {e}", args.cli.display()),
        (Ok(_), None) => args.cli.clone(),
        (Err(e), None) => {
            tracing::warn!(
                "--cli {}: {e}; the exec bridge starts it by that name",
                args.cli.display()
            );
            args.cli.clone()
        }
    };
    let token_path = args
        .tokens
        .clone()
        .or_else(|| blut::paths::store_path(blut::paths::Store::WebTokens).filter(|p| p.exists()));
    let tokens = match token_path {
        Some(p) => {
            let text = std::fs::read_to_string(&p)
                .with_context(|| format!("read token store {}", p.display()))?;
            let store = blut::rbac::TokenStore::parse(&text)
                .map_err(|e| anyhow::anyhow!("token store {}: {e}", p.display()))?;
            tracing::info!("token auth ENABLED ({} )", p.display());
            Some(std::sync::Arc::new(store))
        }
        None => {
            if !args.bind.ip().is_loopback() {
                bail!(
                    "refusing to bind {} without a token store — non-loopback \
                     requires --tokens (ADR 0095 fail-closed custody)",
                    args.bind
                );
            }
            tracing::warn!(
                "no token store — serving UNAUTHENTICATED on loopback only \
                 (create {} to enable auth)",
                blut::paths::store_path(blut::paths::Store::WebTokens)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "a token store".into())
            );
            None
        }
    };

    let audit_path = args.audit.unwrap_or_else(default_audit_path);
    let trigger_from_env = std::env::var_os("BLUT_TRIGGERS").map(std::path::PathBuf::from);
    let trigger_explicit = args.triggers.is_some() || trigger_from_env.is_some();
    let trigger_path = args
        .triggers
        .clone()
        .or(trigger_from_env)
        .or_else(|| blut::paths::store_path(blut::paths::Store::Triggers));
    let triggers = match trigger_path {
        Some(path) if path.exists() => blut::trigger::TriggerConfig::load(&path)
            .with_context(|| format!("load trigger bindings {}", path.display()))?,
        Some(path) if trigger_explicit => {
            bail!("trigger bindings {} do not exist", path.display())
        }
        _ => blut::trigger::TriggerConfig::default(),
    };
    let state = blut_web::AppState {
        tokens,
        lineage_path: None,
        cli,
        audit_path,
        triggers: std::sync::Arc::new(triggers),
    };
    // The editor's start-up refusals (docs/GUI.md §2) come before anything
    // listens: a bind they refuse is never bound, not bound and then dropped.
    let launch_token = match &args.workspace {
        None => None,
        Some(dir) => {
            let token = blut_web::gui::security::LaunchToken::generate()
                .context("make the editor's launch token")?;
            blut_web::gui::security::Access::new(
                &blut_web::gui::security::AccessConfig {
                    bind: args.bind,
                    allow_remote: args.allow_remote_gui,
                    public_origin: args.public_origin.clone(),
                },
                state.tokens.clone(),
                token.clone(),
            )
            .map_err(|e| anyhow!(e))?;
            let workspace = blut_web::gui::workspace::Workspace::open(dir)
                .map_err(|e| anyhow!("workspace {}: {e}", dir.display()))?;
            let programs = blut_web::gui::programs(workspace.root(), &state.cli, &args.dsl)
                .map_err(|e| anyhow!(e))?;
            // And a BLUT setting that names a program, script or directory
            // of code in the workspace, or a relative one with no start
            // directory to read it from, and a home or XDG base directory
            // there (docs/GUI.md §2, item 8).
            blut_web::program::Launcher::check_env(workspace.root()).map_err(|e| anyhow!(e))?;
            if let Some(why) = programs.dsl_missing {
                tracing::warn!(
                    "{why}; .star files are not evaluated until it is installed \
                     and blut-web restarted"
                );
            }
            Some(token)
        }
    };
    // The Computer page's controls without the editor: a launch token of
    // their own, refused before anything listens on an address that is not
    // loopback.
    let computer_token = match (&launch_token, args.computer) {
        (None, true) => {
            if !args.bind.ip().is_loopback() {
                bail!(
                    "refusing --computer on {}: the Computer page's controls change who has \
                     this machine's GPU, and serve loopback only",
                    args.bind
                );
            }
            Some(
                blut_web::gui::security::LaunchToken::generate()
                    .context("make the Computer page's launch token")?,
            )
        }
        _ => None,
    };
    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("bind {}", args.bind))?;
    // Bound first, so the editor's accepted host names carry the real port
    // (`--bind 127.0.0.1:0` included).
    let local = listener.local_addr().context("local address")?;
    let gui = match (args.workspace, launch_token) {
        (Some(workspace), Some(token)) => {
            let gui = blut_web::gui::GuiState::new(
                &state,
                blut_web::gui::GuiConfig {
                    workspace,
                    bind: local,
                    allow_remote: args.allow_remote_gui,
                    public_origin: args.public_origin,
                    dsl: args.dsl,
                },
                token,
            )
            .map_err(|e| anyhow!(e))?;
            blut_web::gui::security::announce(&gui, local.port())
                .context("write the editor's launch URL")?;
            if let Some(warning) = gui.access.plain_http_warning() {
                eprintln!("blut-web: warning: {warning}");
            }
            tracing::info!(
                "plan editor ON for workspace {}",
                gui.workspace.root().display()
            );
            // What the programs it starts do not get from this environment
            // (docs/GUI.md §2, item 8): a venv or a library directory in
            // the workspace, say, is worth seeing before a run fails.
            for note in gui.launcher.notes() {
                tracing::warn!("programs the editor starts: {note}");
            }
            tracing::info!(
                "programs the editor starts run in {} unless a run gives them the workspace",
                gui.launcher.dir().display()
            );
            Some(gui)
        }
        _ => None,
    };
    let computer = match computer_token {
        Some(token) => Some(
            blut_web::host::Computer::standalone(&state, local, token).map_err(|e| anyhow!(e))?,
        ),
        None => None,
    };
    // The Computer page's launch URL, for `blut-web open`. With the editor
    // its launch URL serves (`gui-PORT.url`): the same token opens both.
    if let Some(computer) = &computer {
        computer
            .announce(local.port())
            .context("write the Computer page's launch URL")?;
    }
    let app = blut_web::build_app_with(state, gui, computer);
    tracing::info!("blut-web serving on http://{local}");
    blut_web::serve(listener, app).await.context("serve")?;
    Ok(())
}

/// `$XDG_STATE_HOME/blut/audit.jsonl` (or its legacy place), the audit log
/// when `--audit` is not given.
fn default_audit_path() -> std::path::PathBuf {
    blut::paths::store_path(blut::paths::Store::WebAudit)
        .unwrap_or_else(|| std::path::PathBuf::from("audit.jsonl"))
}

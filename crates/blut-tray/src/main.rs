// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-tray`: the GPU handoff tray icon. See the library docs.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use blut_tray::action::Morning;
use blut_tray::cli::ProcessCli;
use blut_tray::controller::{Controller, Opener, Surface};
use blut_tray::launch;
use blut_tray::sni::SniSurface;
use blut_tray::view::{Inputs, TrayView};

const USAGE: &str = "\
blut-tray — hand the GPU between training and you, from the desktop's tray

Usage: blut-tray [OPTIONS]

Options:
  --cli PATH        The blut CLI to run (default: $BLUT_CLI, else blut on PATH)
  --interval SECS   Read the status every SECS seconds, 2 to 300 (default 5)
  --morning HH:MM   When \"until morning\" ends, local time (default 08:00)
  --once            Print the status and the menu once and exit; needs no
                    desktop
  -h, --help        Print this help
  -V, --version     Print the version

The tray reads `blut host presence show --json` and acts with
`blut host presence set|clear`; it never touches a job itself.";

/// How long one CLI command may take.
const CLI_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, PartialEq, Eq)]
struct Options {
    cli: PathBuf,
    interval: Duration,
    morning: Morning,
    once: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Run(Options),
    Help,
    Version,
}

fn parse_args<I: IntoIterator<Item = String>>(
    args: I,
    blut_cli_env: Option<String>,
) -> Result<Mode, String> {
    let mut opts = Options {
        cli: blut_cli_env
            .filter(|v| !v.trim().is_empty())
            .map_or_else(|| PathBuf::from("blut"), PathBuf::from),
        interval: Duration::from_secs(5),
        morning: Morning::default(),
        once: false,
    };
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => return Ok(Mode::Help),
            "-V" | "--version" => return Ok(Mode::Version),
            "--once" => opts.once = true,
            "--cli" => {
                let v = value("--cli")?;
                if v.trim().is_empty() {
                    return Err("--cli needs a program".into());
                }
                opts.cli = PathBuf::from(v);
            }
            "--interval" => {
                let v = value("--interval")?;
                let secs: u64 = v
                    .parse()
                    .map_err(|_| format!("--interval {v:?} is not a whole number of seconds"))?;
                if !(2..=300).contains(&secs) {
                    return Err(format!("--interval {secs} is outside 2 to 300"));
                }
                opts.interval = Duration::from_secs(secs);
            }
            "--morning" => opts.morning = value("--morning")?.parse()?,
            other => return Err(format!("unexpected argument '{other}'")),
        }
    }
    Ok(Mode::Run(opts))
}

/// Shows nothing: `--once` prints the view itself.
struct NoSurface;

impl Surface for NoSurface {
    fn show(&mut self, _view: TrayView) {}
}

fn opener(cli: PathBuf) -> Opener {
    Box::new(move || {
        let argv = launch::open_argv(
            &cli,
            std::env::var_os("PATH").as_deref(),
            std::env::var("TERMINAL").ok().as_deref(),
        )?;
        launch::spawn_detached(&argv)?;
        Ok(argv.join(" "))
    })
}

fn run(opts: Options) -> Result<(), String> {
    let tz = jiff::tz::TimeZone::system();
    let cli = ProcessCli::new(opts.cli.clone(), CLI_TIMEOUT);
    if opts.once {
        let mut c = Controller::new(cli, NoSurface, tz, opener(opts.cli));
        c.morning = opts.morning;
        c.poll();
        print!("{}", c.view().render());
        return c.status().as_ref().map(|_| ()).map_err(Clone::clone);
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let reading = TrayView::of(&Inputs {
        read: &Err("reading the status…".into()),
        last: None,
        now_ms: 0,
        tz: &tz,
        morning: opts.morning,
    });
    let surface = SniSurface::spawn(reading, tx)?;
    let mut c = Controller::new(cli, surface, tz, opener(opts.cli));
    c.morning = opts.morning;
    c.run(rx, opts.interval);
    Ok(())
}

fn main() -> ExitCode {
    let mode = match parse_args(std::env::args().skip(1), std::env::var("BLUT_CLI").ok()) {
        Ok(mode) => mode,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let result = match mode {
        Mode::Help => {
            println!("{USAGE}");
            Ok(())
        }
        Mode::Version => {
            println!("blut-tray {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Mode::Run(opts) => run(opts),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("blut-tray: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Mode, String> {
        parse_args(args.iter().map(|a| a.to_string()), None)
    }

    #[test]
    fn options_parse_and_typos_are_refused() {
        let Ok(Mode::Run(o)) = parse(&[]) else {
            panic!("no options is a run")
        };
        assert_eq!(o.cli, PathBuf::from("blut"));
        assert_eq!(o.interval, Duration::from_secs(5));
        assert!(!o.once);
        let Ok(Mode::Run(o)) = parse(&[
            "--cli",
            "/opt/blut",
            "--interval",
            "10",
            "--morning",
            "07:30",
            "--once",
        ]) else {
            panic!("all options")
        };
        assert_eq!(o.cli, PathBuf::from("/opt/blut"));
        assert_eq!(o.interval, Duration::from_secs(10));
        assert_eq!(
            o.morning,
            Morning {
                hour: 7,
                minute: 30
            }
        );
        assert!(o.once);
        assert_eq!(parse(&["--help"]), Ok(Mode::Help));
        assert_eq!(parse(&["-V"]), Ok(Mode::Version));
        for bad in [
            &["--interval", "1"][..],
            &["--interval", "301"],
            &["--interval", "x"],
            &["--interval"],
            &["--morning", "25:00"],
            &["--cli", ""],
            &["--onse"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn blut_cli_env_is_the_default_program() {
        let Ok(Mode::Run(o)) = parse_args(Vec::<String>::new(), Some("/x/blut".into())) else {
            panic!("a run")
        };
        assert_eq!(o.cli, PathBuf::from("/x/blut"));
        let Ok(Mode::Run(o)) = parse_args(Vec::<String>::new(), Some("  ".into())) else {
            panic!("a run")
        };
        assert_eq!(o.cli, PathBuf::from("blut"));
    }
}
